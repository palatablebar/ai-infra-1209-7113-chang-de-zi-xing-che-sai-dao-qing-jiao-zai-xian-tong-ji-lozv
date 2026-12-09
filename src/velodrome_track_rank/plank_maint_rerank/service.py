"""Strict half-open maintenance exclusion and batch-invariant decay reranking service."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from velodrome_track_rank.cadence_div_mixer.contracts import MixedSlotItem

from .contracts import (
    BatchRerankItem,
    MaintFilterError,
    MaintRerankResult,
    MaintWindow,
    RerankedTrackSlot,
)


def intervals_overlap_half_open(
    start_a: int,
    end_a: int,
    start_b: int,
    end_b: int,
) -> bool:
    """Return True iff half-open intervals [start_a, end_a) and [start_b, end_b) intersect."""
    if start_a >= end_a or start_b >= end_b:
        return False
    return start_a < end_b and start_b < end_a


def merge_maint_windows(
    *window_groups: Sequence[MaintWindow | Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Merge request, current-policy, and seed-default windows with stable de-duplication.

    Groups are applied in priority order; the first occurrence of the same
    ``(window_id, interval, zone, activity)`` wins so collision attribution stays deterministic.
    """
    merged: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for group in window_groups:
        for raw in group or ():
            if isinstance(raw, MaintWindow):
                row = raw.to_dict()
            elif isinstance(raw, Mapping):
                row = dict(raw)
            else:
                raise MaintFilterError("INVALID_MAINT_ROW", "maintenance window must be a mapping")
            try:
                key = (
                    str(row.get("window_id", "")),
                    int(row["start_min"]),
                    int(row["end_min"]),
                    str(row.get("zone", "all")).strip().lower(),
                    str(row.get("activity", "plank_sanding")).strip(),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise MaintFilterError("INVALID_MAINT_WINDOW", f"cannot merge maintenance window: {exc}") from exc
            if key in seen:
                continue
            seen.add(key)
            merged.append(row)
    return merged


class MaintRerankCache:
    """Config-hash-bound cache for maintenance rerank outcomes."""

    def __init__(self, active_config_hash: str = "bootstrap") -> None:
        self.active_config_hash = active_config_hash
        self._entries: dict[str, MaintRerankResult] = {}
        self.invalidation_count: int = 0

    def invalidate_for_config(self, new_config_hash: str) -> int:
        cleared = len(self._entries)
        if new_config_hash != self.active_config_hash:
            self._entries.clear()
            self.active_config_hash = new_config_hash
            self.invalidation_count += 1
        return cleared

    def get(self, config_hash: str, key: str) -> MaintRerankResult | None:
        if config_hash != self.active_config_hash:
            return None
        hit = self._entries.get(key)
        if hit is None or hit.config_hash != config_hash:
            return None
        return MaintRerankResult(
            request_id=hit.request_id,
            config_hash=hit.config_hash,
            cache_hit=True,
            kept_slots=hit.kept_slots,
            excluded_slots=hit.excluded_slots,
        )

    def put(self, config_hash: str, key: str, value: MaintRerankResult) -> None:
        if config_hash != self.active_config_hash:
            return
        self._entries[key] = value

    def size(self) -> int:
        return len(self._entries)


class PlankMaintRerankService:
    """Filters wooden plank sanding windows and applies batch-invariant proximity decay."""

    def __init__(self, cache: MaintRerankCache | None = None) -> None:
        self.cache = cache or MaintRerankCache()

    def invalidate_cache(self, new_config_hash: str) -> int:
        return self.cache.invalidate_for_config(new_config_hash)

    def coerce_windows(self, raw_windows: Sequence[MaintWindow | Mapping[str, Any]]) -> tuple[MaintWindow, ...]:
        """Validate and parse maintenance intervals, rejecting inverted or empty bounds."""
        parsed: list[MaintWindow] = []
        for item in raw_windows:
            if isinstance(item, MaintWindow):
                parsed.append(item)
            elif isinstance(item, Mapping):
                parsed.append(MaintWindow.from_mapping(item))
            else:
                raise MaintFilterError("INVALID_MAINT_ROW", "maintenance window must be a mapping")
        return tuple(parsed)

    def rerank_mixed_slots(
        self,
        request_id: str,
        mixed_items: Sequence[MixedSlotItem],
        maint_windows: Sequence[MaintWindow | Mapping[str, Any]],
        decay_lambda: float,
        config_hash: str,
        maint_buffer_minutes: int = 0,
    ) -> MaintRerankResult:
        """Convert cadence-mixed items to BatchRerankItems and apply single-request reranking."""
        batch_items = [
            BatchRerankItem(
                slot_id=item.slot_id,
                pace_group=item.pace_group,
                zone=item.zone,
                start_min=item.start_min,
                end_min=item.end_min,
                lead_hours=item.lead_hours,
                base_score=item.diversity_adjusted_score,
                valid_mask=True,
            )
            for item in mixed_items
        ]
        return self.rerank_single(
            request_id=request_id,
            items=batch_items,
            maint_windows=maint_windows,
            decay_lambda=decay_lambda,
            config_hash=config_hash,
            maint_buffer_minutes=maint_buffer_minutes,
        )

    def rerank_single(
        self,
        request_id: str,
        items: Sequence[BatchRerankItem],
        maint_windows: Sequence[MaintWindow | Mapping[str, Any]],
        decay_lambda: float,
        config_hash: str,
        maint_buffer_minutes: int = 0,
    ) -> MaintRerankResult:
        """Filter maintenance collisions and apply per-item decay deterministically."""
        if not math.isfinite(decay_lambda) or decay_lambda < 0.0:
            raise MaintFilterError("INVALID_DECAY_LAMBDA", f"decay_lambda must be >= 0, got {decay_lambda}")
        if maint_buffer_minutes < 0:
            raise MaintFilterError("INVALID_BUFFER_MINUTES", "maint_buffer_minutes must be >= 0")

        windows = self.coerce_windows(maint_windows)
        if self.cache.active_config_hash != config_hash:
            self.cache.invalidate_for_config(config_hash)

        cache_key = self._build_cache_key(
            request_id=request_id,
            items=items,
            windows=windows,
            decay_lambda=decay_lambda,
            maint_buffer_minutes=maint_buffer_minutes,
            config_hash=config_hash,
        )
        cached = self.cache.get(config_hash, cache_key)
        if cached is not None:
            return cached

        kept_candidates: list[RerankedTrackSlot] = []
        excluded: list[dict[str, Any]] = []

        for item in items:
            if not item.valid_mask:
                continue
            if item.start_min < 0 or item.end_min > 1440 or item.start_min >= item.end_min:
                excluded.append(
                    {
                        "slot_id": item.slot_id,
                        "reason": "INVALID_SLOT_INTERVAL",
                        "window_id": "",
                    }
                )
                continue

            collision = self._find_maint_collision(
                slot_start=item.start_min,
                slot_end=item.end_min,
                slot_zone=item.zone,
                windows=windows,
                buffer_min=maint_buffer_minutes,
            )
            if collision is not None:
                excluded.append(
                    {
                        "slot_id": item.slot_id,
                        "reason": f"MAINT_WINDOW_OVERLAP:{collision.activity}",
                        "window_id": collision.window_id,
                        "maint_interval": [collision.start_min, collision.end_min],
                    }
                )
                continue

            # Strictly local per-item decay weighting preserves batch invariance
            lead_clamped = max(0.0, float(item.lead_hours))
            decay_w = math.exp(-decay_lambda * lead_clamped)
            final_score = float(item.base_score) * decay_w
            kept_candidates.append(
                RerankedTrackSlot(
                    final_rank=0,
                    slot_id=item.slot_id,
                    pace_group=item.pace_group,
                    zone=item.zone,
                    start_min=item.start_min,
                    end_min=item.end_min,
                    lead_hours=item.lead_hours,
                    base_score=float(item.base_score),
                    decay_weight=decay_w,
                    final_score=final_score,
                )
            )

        kept_candidates.sort(key=lambda slot: (-slot.final_score, -slot.base_score, slot.slot_id))
        numbered = tuple(
            RerankedTrackSlot(
                final_rank=idx,
                slot_id=slot.slot_id,
                pace_group=slot.pace_group,
                zone=slot.zone,
                start_min=slot.start_min,
                end_min=slot.end_min,
                lead_hours=slot.lead_hours,
                base_score=slot.base_score,
                decay_weight=slot.decay_weight,
                final_score=slot.final_score,
            )
            for idx, slot in enumerate(kept_candidates, start=1)
        )
        result = MaintRerankResult(
            request_id=request_id,
            config_hash=config_hash,
            cache_hit=False,
            kept_slots=numbered,
            excluded_slots=tuple(excluded),
        )
        self.cache.put(config_hash, cache_key, result)
        return result

    def rerank_batch(
        self,
        batch_requests: Sequence[tuple[str, Sequence[BatchRerankItem]]],
        maint_windows: Sequence[MaintWindow | Mapping[str, Any]],
        decay_lambda: float,
        config_hash: str,
        maint_buffer_minutes: int = 0,
    ) -> tuple[MaintRerankResult, ...]:
        """Rerank mixed-length padded mini-batch while preserving exact single-item invariance."""
        if not batch_requests:
            return ()
        max_len = max(len(items) for _, items in batch_requests)
        padded_rows: list[tuple[str, list[BatchRerankItem]]] = []
        for req_id, items in batch_requests:
            row = list(items)
            pad_idx = 0
            while len(row) < max_len:
                row.append(BatchRerankItem.padding_dummy(pad_idx))
                pad_idx += 1
            padded_rows.append((req_id, row))

        # Each padded row masks out valid_mask=False entries independently; zero cross-row bleed
        return tuple(
            self.rerank_single(
                request_id=req_id,
                items=row,
                maint_windows=maint_windows,
                decay_lambda=decay_lambda,
                config_hash=config_hash,
                maint_buffer_minutes=maint_buffer_minutes,
            )
            for req_id, row in padded_rows
        )

    @staticmethod
    def _find_maint_collision(
        slot_start: int,
        slot_end: int,
        slot_zone: str,
        windows: Sequence[MaintWindow],
        buffer_min: int,
    ) -> MaintWindow | None:
        norm_zone = slot_zone.strip().lower()
        for win in windows:
            if win.zone != "all" and win.zone != norm_zone:
                continue
            eff_start = max(0, win.start_min - buffer_min)
            eff_end = min(1440, win.end_min + buffer_min)
            if intervals_overlap_half_open(slot_start, slot_end, eff_start, eff_end):
                return win
        return None

    @staticmethod
    def _build_cache_key(
        request_id: str,
        items: Sequence[BatchRerankItem],
        windows: Sequence[MaintWindow],
        decay_lambda: float,
        maint_buffer_minutes: int,
        config_hash: str,
    ) -> str:
        valid_items = [
            {
                "id": it.slot_id,
                "p": it.pace_group,
                "z": it.zone,
                "s": it.start_min,
                "e": it.end_min,
                "lh": it.lead_hours,
                "bs": round(it.base_score, 10),
            }
            for it in items
            if it.valid_mask
        ]
        payload = {
            "req": request_id,
            "cfg": config_hash,
            "lam": decay_lambda,
            "buf": maint_buffer_minutes,
            "items": valid_items,
            "wins": [w.to_dict() for w in windows],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
