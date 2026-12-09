"""Shifted LogSumExp, temperature-scaled Softmax, and free-energy OOD ranker."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from velodrome_track_rank.pace_welford_norm.contracts import NormalizedTrackFeatures
from velodrome_track_rank.rider_ctx_prep.contracts import RiderContextProfile

from .contracts import (
    BankRankingError,
    BankSafetyRankResult,
    RankedTrackSlot,
    RankPolicyWeights,
    TrackSlotCandidate,
)


@dataclass(frozen=True)
class CandidateEvaluation:
    """Chunk-local per-slot safety verdict and raw logit, independent of batch order."""

    cand: TrackSlotCandidate
    logit: float
    issues: tuple[str, ...]
    ood_reasons: tuple[str, ...]
    missing_norm: bool = False


def stable_log_sum_exp(logits: Sequence[float]) -> float:
    """Compute log(sum(exp(x_i))) safely using local maximum shift."""
    if not logits:
        raise BankRankingError("EMPTY_LOGITS", "cannot compute LogSumExp over empty sequence")
    values = [float(x) for x in logits]
    for x in values:
        if not math.isfinite(x):
            raise BankRankingError("NON_FINITE_LOGIT", f"logit must be finite, got {x!r}")
    peak = max(values)
    shifted_sum = math.fsum(math.exp(x - peak) for x in values)
    return peak + math.log(shifted_sum)


def temperature_scaled_softmax(
    logits: Sequence[float],
    temperature: float = 1.0,
) -> tuple[float, ...]:
    """Compute calibrated probabilities via local-maximum-shifted Softmax(z / T)."""
    if not logits:
        return ()
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise BankRankingError("INVALID_TEMPERATURE", f"temperature must be > 0, got {temperature!r}")
    scaled = [float(x) / temp for x in logits]
    for val in scaled:
        if not math.isfinite(val):
            raise BankRankingError("NON_FINITE_LOGIT", f"scaled logit is non-finite: {val!r}")
    peak = max(scaled)
    exps = [math.exp(val - peak) for val in scaled]
    denom = math.fsum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(exps)
        return tuple(uniform for _ in exps)
    return tuple(val / denom for val in exps)


def helmholtz_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy E(z; T) = -T * LogSumExp(z / T) for OOD detection."""
    if not logits:
        return math.inf
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise BankRankingError("INVALID_TEMPERATURE", f"temperature must be > 0, got {temperature!r}")
    scaled = [float(x) / temp for x in logits]
    return -temp * stable_log_sum_exp(scaled)


def compute_expected_calibration_error(
    confidences: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> float:
    """Compute multi-bin Expected Calibration Error (ECE) over predicted confidences."""
    if len(confidences) != len(labels):
        raise BankRankingError("CALIBRATION_LENGTH_MISMATCH", "confidences and labels length mismatch")
    if not confidences:
        return 0.0
    if n_bins < 1:
        raise BankRankingError("INVALID_BIN_COUNT", "n_bins must be >= 1")
    total = len(confidences)
    ece = 0.0
    for b in range(n_bins):
        low = b / n_bins
        high = (b + 1) / n_bins
        indices = [
            idx
            for idx, conf in enumerate(confidences)
            if (low <= conf <= high if b == n_bins - 1 else low <= conf < high)
        ]
        if not indices:
            continue
        avg_conf = math.fsum(confidences[idx] for idx in indices) / len(indices)
        avg_acc = math.fsum(1.0 if labels[idx] > 0 else 0.0 for idx in indices) / len(indices)
        ece += (len(indices) / total) * abs(avg_acc - avg_conf)
    return ece


class ScoreCalibrationCache:
    """Config-hash-bound result cache that rejects stale policy generations."""

    def __init__(self, active_config_hash: str = "bootstrap") -> None:
        self.active_config_hash = active_config_hash
        self._store: dict[str, BankSafetyRankResult] = {}
        self.invalidation_count: int = 0

    def invalidate_for_config(self, new_config_hash: str) -> int:
        """Clear cached rankings whenever upstream policy config_hash changes."""
        cleared = len(self._store)
        if new_config_hash != self.active_config_hash:
            self._store.clear()
            self.active_config_hash = new_config_hash
            self.invalidation_count += 1
        return cleared

    def get(self, config_hash: str, cache_key: str) -> BankSafetyRankResult | None:
        if config_hash != self.active_config_hash:
            return None
        cached = self._store.get(cache_key)
        if cached is None or cached.config_hash != config_hash:
            return None
        return BankSafetyRankResult(
            rider_id=cached.rider_id,
            config_hash=cached.config_hash,
            temperature=cached.temperature,
            free_energy=cached.free_energy,
            ood_rejected=cached.ood_rejected,
            ood_reasons=cached.ood_reasons,
            cache_hit=True,
            ranked_slots=cached.ranked_slots,
            blocked_slots=cached.blocked_slots,
        )

    def put(self, config_hash: str, cache_key: str, result: BankSafetyRankResult) -> None:
        if config_hash != self.active_config_hash:
            return
        self._store[cache_key] = result

    def size(self) -> int:
        return len(self._store)


class BankSafetyRankerService:
    """Precision ranker combining bank-angle safety, Welford features, and OOD gating."""

    def __init__(self, cache: ScoreCalibrationCache | None = None) -> None:
        self.cache = cache or ScoreCalibrationCache()

    def invalidate_cache(self, new_config_hash: str) -> int:
        """Invalidate ranker cache upon upstream policy config_hash rotation."""
        return self.cache.invalidate_for_config(new_config_hash)

    def score_and_rank(
        self,
        rider: RiderContextProfile,
        candidates: Sequence[TrackSlotCandidate],
        normalized_features: Mapping[str, NormalizedTrackFeatures],
        weights: RankPolicyWeights,
        config_hash: str,
    ) -> BankSafetyRankResult:
        """Score slots, calibrate Softmax probabilities, and gate OOD inputs by free energy."""
        if not candidates:
            raise BankRankingError("NO_CANDIDATES", "candidate slot list cannot be empty")
        if self.cache.active_config_hash != config_hash:
            self.cache.invalidate_for_config(config_hash)

        key = self._make_cache_key(rider, candidates, normalized_features, weights, config_hash)
        cached = self.cache.get(config_hash, key)
        if cached is not None:
            return cached

        evaluations = [
            self._evaluate_candidate(rider, cand, normalized_features, weights)
            for cand in candidates
        ]
        result = self._assemble_rank_result(
            rider=rider,
            weights=weights,
            config_hash=config_hash,
            evaluations=evaluations,
        )
        self.cache.put(config_hash, key, result)
        return result

    def score_and_rank_chunked(
        self,
        rider: RiderContextProfile,
        candidates: Sequence[TrackSlotCandidate],
        normalized_features: Mapping[str, NormalizedTrackFeatures],
        weights: RankPolicyWeights,
        config_hash: str,
        *,
        chunks: Sequence[Sequence[Any]] | None = None,
        chunk_size: int | None = None,
        chunk_seed: int | None = None,
        chunk_order: Sequence[int] | None = None,
        pad_empty: bool = False,
    ) -> BankSafetyRankResult:
        """Score candidates fed as arbitrarily ordered or empty-padded chunks.

        Every per-slot safety check and raw logit is computed inside its chunk, so chunk
        order, chunk boundaries, and padding dummies cannot change a slot's safety score.
        The temperature Softmax calibration, free-energy gate, and final ordering are
        reduced over the canonical ``candidates`` order, producing a result element-wise
        identical to :meth:`score_and_rank` on the complete candidate list.
        """
        if not candidates:
            raise BankRankingError("NO_CANDIDATES", "candidate slot list cannot be empty")
        if self.cache.active_config_hash != config_hash:
            self.cache.invalidate_for_config(config_hash)

        key = self._make_cache_key(rider, candidates, normalized_features, weights, config_hash)
        cached = self.cache.get(config_hash, key)
        if cached is not None:
            return cached

        resolved_chunks = self._resolve_candidate_chunks(
            candidates,
            chunks=chunks,
            chunk_size=chunk_size,
            chunk_seed=chunk_seed,
            chunk_order=chunk_order,
            pad_empty=pad_empty,
        )

        evaluations_by_id: dict[str, CandidateEvaluation] = {}
        chunk_seen_ids: list[str] = []
        for chunk in resolved_chunks:
            for member in chunk:
                cand = self._coerce_chunk_member(member)
                if cand is None:
                    # Empty slot / padding dummy with valid_mask=False carries no signal.
                    continue
                if cand.slot_id in evaluations_by_id:
                    raise BankRankingError(
                        "CHUNK_DUPLICATE_SLOT",
                        f"slot '{cand.slot_id}' appears in more than one candidate chunk",
                    )
                evaluation = self._evaluate_candidate(rider, cand, normalized_features, weights)
                evaluations_by_id[cand.slot_id] = evaluation
                chunk_seen_ids.append(cand.slot_id)

        canonical_ids = [cand.slot_id for cand in candidates]
        missing = [slot_id for slot_id in canonical_ids if slot_id not in evaluations_by_id]
        if missing:
            raise BankRankingError(
                "CHUNK_COVERAGE_MISMATCH",
                f"candidate chunks omit {len(missing)} slot(s), e.g. {missing[:5]}",
            )
        canonical_set = set(canonical_ids)
        extra = [slot_id for slot_id in chunk_seen_ids if slot_id not in canonical_set]
        if extra:
            raise BankRankingError(
                "CHUNK_COVERAGE_MISMATCH",
                f"candidate chunks contain {len(extra)} unknown slot(s), e.g. {extra[:5]}",
            )

        evaluations = [evaluations_by_id[slot_id] for slot_id in canonical_ids]
        result = self._assemble_rank_result(
            rider=rider,
            weights=weights,
            config_hash=config_hash,
            evaluations=evaluations,
        )
        self.cache.put(config_hash, key, result)
        return result

    def _evaluate_candidate(
        self,
        rider: RiderContextProfile,
        cand: TrackSlotCandidate,
        normalized_features: Mapping[str, NormalizedTrackFeatures],
        weights: RankPolicyWeights,
    ) -> CandidateEvaluation:
        """Compute the chunk-local, order-independent safety verdict and raw logit."""
        norm = normalized_features.get(cand.slot_id)
        if norm is None:
            return CandidateEvaluation(
                cand=cand,
                logit=-500.0,
                issues=("MISSING_NORMALIZED_FEATURES",),
                ood_reasons=(),
                missing_norm=True,
            )

        slot_issues = self._check_slot_safety(rider, cand, norm, weights)
        logit = self._compute_slot_logit(rider, cand, norm, weights)

        ood_reasons: list[str] = []
        z_mag = max(abs(v) for v in norm.z_scores.values()) if norm.z_scores else 0.0
        if z_mag > weights.max_z_magnitude:
            ood_reasons.append(f"EXTREME_TELEMETRY_DRIFT:{cand.slot_id}")
        if cand.air_density_kgm3 <= 0.5 or cand.air_density_kgm3 >= 2.0:
            ood_reasons.append(f"IMPOSSIBLE_AIR_DENSITY:{cand.slot_id}")

        return CandidateEvaluation(
            cand=cand,
            logit=logit,
            issues=tuple(slot_issues),
            ood_reasons=tuple(ood_reasons),
        )

    def _assemble_rank_result(
        self,
        *,
        rider: RiderContextProfile,
        weights: RankPolicyWeights,
        config_hash: str,
        evaluations: Sequence[CandidateEvaluation],
    ) -> BankSafetyRankResult:
        """Reduce chunk-local evaluations into the canonical calibrated ranking result."""
        blocked_items: list[RankedTrackSlot] = []
        eligible_items: list[tuple[TrackSlotCandidate, float]] = []
        ood_reasons: list[str] = []

        for evaluation in evaluations:
            cand = evaluation.cand
            ood_reasons.extend(evaluation.ood_reasons)

            if evaluation.missing_norm:
                blocked_items.append(
                    RankedTrackSlot(
                        slot_id=cand.slot_id,
                        pace_group=cand.pace_group,
                        zone=cand.zone,
                        start_min=cand.start_min,
                        end_min=cand.end_min,
                        bank_angle_deg=cand.bank_angle_deg,
                        lead_hours=cand.lead_hours,
                        raw_logit=-500.0,
                        calibrated_prob=0.0,
                        safety_eligible=False,
                        rejection_reasons=("MISSING_NORMALIZED_FEATURES",),
                    )
                )
                continue

            if evaluation.issues:
                blocked_items.append(
                    RankedTrackSlot(
                        slot_id=cand.slot_id,
                        pace_group=cand.pace_group,
                        zone=cand.zone,
                        start_min=cand.start_min,
                        end_min=cand.end_min,
                        bank_angle_deg=cand.bank_angle_deg,
                        lead_hours=cand.lead_hours,
                        raw_logit=evaluation.logit,
                        calibrated_prob=0.0,
                        safety_eligible=False,
                        rejection_reasons=evaluation.issues,
                    )
                )
            else:
                eligible_items.append((cand, evaluation.logit))

        if not eligible_items:
            unique_ood = tuple(dict.fromkeys(ood_reasons + ["NO_SAFE_ELIGIBLE_SLOTS"]))
            return BankSafetyRankResult(
                rider_id=rider.rider_id,
                config_hash=config_hash,
                temperature=weights.temperature,
                free_energy=math.inf,
                ood_rejected=True,
                ood_reasons=unique_ood,
                cache_hit=False,
                ranked_slots=(),
                blocked_slots=tuple(blocked_items),
            )

        logits = [logit for _, logit in eligible_items]
        probs = temperature_scaled_softmax(logits, temperature=weights.temperature)
        free_energy = helmholtz_free_energy(logits, temperature=weights.temperature)

        if free_energy > weights.max_free_energy:
            ood_reasons.append(
                f"FREE_ENERGY_EXCEEDED:{free_energy:.4f}>{weights.max_free_energy:.4f}"
            )
        ood_rejected = len(ood_reasons) > 0

        scored: list[RankedTrackSlot] = []
        for (cand, logit), prob in zip(eligible_items, probs):
            scored.append(
                RankedTrackSlot(
                    slot_id=cand.slot_id,
                    pace_group=cand.pace_group,
                    zone=cand.zone,
                    start_min=cand.start_min,
                    end_min=cand.end_min,
                    bank_angle_deg=cand.bank_angle_deg,
                    lead_hours=cand.lead_hours,
                    raw_logit=logit,
                    calibrated_prob=prob,
                    safety_eligible=not ood_rejected,
                    rejection_reasons=("OOD_GATE_TRIGGERED",) if ood_rejected else (),
                )
            )

        scored.sort(key=lambda item: (-item.calibrated_prob, -item.raw_logit, item.slot_id))
        return BankSafetyRankResult(
            rider_id=rider.rider_id,
            config_hash=config_hash,
            temperature=weights.temperature,
            free_energy=free_energy,
            ood_rejected=ood_rejected,
            ood_reasons=tuple(dict.fromkeys(ood_reasons)),
            cache_hit=False,
            ranked_slots=tuple(scored),
            blocked_slots=tuple(blocked_items),
        )

    @staticmethod
    def _resolve_candidate_chunks(
        candidates: Sequence[TrackSlotCandidate],
        *,
        chunks: Sequence[Sequence[Any]] | None,
        chunk_size: int | None,
        chunk_seed: int | None,
        chunk_order: Sequence[int] | None,
        pad_empty: bool,
    ) -> list[list[Any]]:
        """Normalize chunk inputs into an ordered list of chunk member lists."""
        if chunks is not None:
            resolved: list[list[Any]] = [list(chunk) for chunk in chunks]
            if chunk_order is not None:
                order = [int(idx) for idx in chunk_order]
                if sorted(order) != list(range(len(resolved))):
                    raise BankRankingError(
                        "INVALID_CHUNK_ORDER",
                        "chunk_order must be a permutation of chunk indices",
                    )
                resolved = [resolved[idx] for idx in order]
            elif chunk_seed is not None:
                random.Random(int(chunk_seed)).shuffle(resolved)
        else:
            if chunk_size is None or int(chunk_size) <= 0:
                resolved = [list(candidates)]
            else:
                size = int(chunk_size)
                resolved = [list(candidates[i : i + size]) for i in range(0, len(candidates), size)]
                if chunk_order is not None:
                    order = [int(idx) for idx in chunk_order]
                    if sorted(order) != list(range(len(resolved))):
                        raise BankRankingError(
                            "INVALID_CHUNK_ORDER",
                            "chunk_order must be a permutation of chunk indices",
                        )
                    resolved = [resolved[idx] for idx in order]
                elif chunk_seed is not None:
                    random.Random(int(chunk_seed)).shuffle(resolved)

        if pad_empty and resolved:
            target_len = max(len(chunk) for chunk in resolved)
            for chunk in resolved:
                while len(chunk) < target_len:
                    chunk.append(None)  # explicit empty padding slot, masked during scoring
        return resolved

    @staticmethod
    def _coerce_chunk_member(member: Any) -> TrackSlotCandidate | None:
        """Convert a chunk member to a candidate; return None for masked padding slots."""
        if member is None:
            return None
        if isinstance(member, TrackSlotCandidate):
            return member
        if isinstance(member, Mapping):
            if member.get("valid_mask", True) is False:
                return None
            return TrackSlotCandidate.from_mapping(member)
        if getattr(member, "valid_mask", True) is False:
            return None
        if hasattr(member, "slot_id") and hasattr(member, "base_logit_bias"):
            return member  # type: ignore[return-value]
        raise BankRankingError(
            "INVALID_CHUNK_MEMBER",
            f"candidate chunk member must be a TrackSlotCandidate or mapping, got {type(member)!r}",
        )

    def _check_slot_safety(
        self,
        rider: RiderContextProfile,
        cand: TrackSlotCandidate,
        norm: NormalizedTrackFeatures,
        weights: RankPolicyWeights,
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        if cand.bank_angle_deg > rider.max_bank_deg + 1e-6:
            reasons.append("EXCEEDS_RIDER_BANK_TOLERANCE")
        if cand.bank_friction_mu < weights.min_rubber_grip_mu:
            reasons.append("LOW_PINE_RUBBER_GRIP")
        if rider.fitness_tier == "novice" and cand.pace_group == "sprint" and cand.bank_angle_deg > 40.0:
            reasons.append("NOVICE_SPRINT_STEEP_BANK_GUARD")
        if cand.start_min >= cand.end_min:
            reasons.append("INVALID_SLOT_INTERVAL")
        if any(not math.isfinite(v) for v in norm.z_scores.values()):
            reasons.append("NON_FINITE_Z_SCORE")
        return tuple(reasons)

    def _compute_slot_logit(
        self,
        rider: RiderContextProfile,
        cand: TrackSlotCandidate,
        norm: NormalizedTrackFeatures,
        weights: RankPolicyWeights,
    ) -> float:
        z = norm.z_scores
        bank_margin = max(-2.0, min(2.0, (rider.max_bank_deg - cand.bank_angle_deg) / 10.0))
        pace_match = 1.0 if cand.pace_group == rider.target_pace_group else 0.15
        window_overlap = self._overlap_ratio(
            rider.preferred_start_min,
            rider.preferred_end_min,
            cand.start_min,
            cand.end_min,
        )
        logit = (
            cand.base_logit_bias
            + weights.grip_z * z.get("bank_friction_mu", 0.0)
            + weights.humidity_z * z.get("track_humidity_pct", 0.0)
            + weights.speed_z * z.get("lane_speed_kph", 0.0) * rider.fitness_factor
            + weights.wear_z * z.get("plank_wear_idx", 0.0)
            + weights.bank_margin * bank_margin
            + weights.pace_match * pace_match
            + 0.75 * window_overlap
        )
        return float(logit)

    @staticmethod
    def _overlap_ratio(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
        inter = max(0, min(a_end, b_end) - max(a_start, b_start))
        denom = max(1, b_end - b_start)
        return min(1.0, inter / denom)

    @staticmethod
    def _make_cache_key(
        rider: RiderContextProfile,
        candidates: Sequence[TrackSlotCandidate],
        normalized_features: Mapping[str, NormalizedTrackFeatures],
        weights: RankPolicyWeights,
        config_hash: str,
    ) -> str:
        payload = {
            "config_hash": config_hash,
            "rider": rider.to_dict(),
            "weights": {
                "t": weights.temperature,
                "fe": weights.max_free_energy,
                "grip": weights.min_rubber_grip_mu,
            },
            "slots": [
                {
                    "id": c.slot_id,
                    "p": c.pace_group,
                    "s": c.start_min,
                    "e": c.end_min,
                    "b": c.bank_angle_deg,
                    "bias": c.base_logit_bias,
                    "z": normalized_features[c.slot_id].z_scores if c.slot_id in normalized_features else {},
                }
                for c in candidates
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
