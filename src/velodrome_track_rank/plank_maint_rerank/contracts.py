"""Contracts for half-open plank maintenance intervals and batch-invariant reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


class MaintFilterError(ValueError):
    """Raised when maintenance windows or rerank batch inputs violate interval invariants."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class MaintWindow:
    """Strict half-open [start_min, end_min) pine-plank sanding or varnish maintenance block."""

    window_id: str
    start_min: int
    end_min: int
    zone: str = "all"
    activity: str = "plank_sanding"

    def __post_init__(self) -> None:
        if self.start_min < 0 or self.end_min > 1440 or self.start_min >= self.end_min:
            raise MaintFilterError(
                "INVALID_MAINT_WINDOW",
                f"window '{self.window_id}' [{self.start_min}, {self.end_min}) must satisfy 0 <= start < end <= 1440",
            )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "MaintWindow":
        return cls(
            window_id=str(raw["window_id"]).strip(),
            start_min=int(raw["start_min"]),
            end_min=int(raw["end_min"]),
            zone=str(raw.get("zone", "all")).strip().lower() or "all",
            activity=str(raw.get("activity", "plank_sanding")).strip() or "plank_sanding",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "start_min": self.start_min,
            "end_min": self.end_min,
            "zone": self.zone,
            "activity": self.activity,
        }


@dataclass(frozen=True)
class BatchRerankItem:
    """Single slot entry inside a potentially padded mini-batch with explicit validity mask."""

    slot_id: str
    pace_group: str
    zone: str
    start_min: int
    end_min: int
    lead_hours: float
    base_score: float
    valid_mask: bool = True

    @classmethod
    def padding_dummy(cls, pad_index: int) -> "BatchRerankItem":
        return cls(
            slot_id=f"__PAD_{pad_index}__",
            pace_group="pad",
            zone="pad",
            start_min=0,
            end_min=1,
            lead_hours=0.0,
            base_score=-1e9,
            valid_mask=False,
        )


@dataclass(frozen=True)
class RerankedTrackSlot:
    """Final slot record after maintenance exclusion and proximity decay weighting."""

    final_rank: int
    slot_id: str
    pace_group: str
    zone: str
    start_min: int
    end_min: int
    lead_hours: float
    base_score: float
    decay_weight: float
    final_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_rank": self.final_rank,
            "slot_id": self.slot_id,
            "pace_group": self.pace_group,
            "zone": self.zone,
            "start_min": self.start_min,
            "end_min": self.end_min,
            "lead_hours": self.lead_hours,
            "base_score": round(self.base_score, 8),
            "decay_weight": round(self.decay_weight, 8),
            "final_score": round(self.final_score, 8),
        }


@dataclass(frozen=True)
class MaintRerankResult:
    """Reranking output containing surviving slots, excluded maintenance collisions, and cache state."""

    request_id: str
    config_hash: str
    cache_hit: bool
    kept_slots: tuple[RerankedTrackSlot, ...]
    excluded_slots: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "kept_count": len(self.kept_slots),
            "excluded_count": len(self.excluded_slots),
            "kept_slots": [item.to_dict() for item in self.kept_slots],
            "excluded_slots": list(self.excluded_slots),
        }
