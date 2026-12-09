"""Contracts for pace-group sliding-window diversity mixing and largest-remainder quotas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class CadenceMixError(ValueError):
    """Raised when diversity mixing quotas or window constraints are invalid."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class MixedSlotItem:
    """Single slot placed into the diversified track schedule."""

    rank_pos: int
    slot_id: str
    pace_group: str
    zone: str
    start_min: int
    end_min: int
    lead_hours: float
    raw_logit: float
    calibrated_prob: float
    diversity_adjusted_score: float
    relaxed_window_constraint: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_pos": self.rank_pos,
            "slot_id": self.slot_id,
            "pace_group": self.pace_group,
            "zone": self.zone,
            "start_min": self.start_min,
            "end_min": self.end_min,
            "lead_hours": self.lead_hours,
            "raw_logit": round(self.raw_logit, 8),
            "calibrated_prob": round(self.calibrated_prob, 8),
            "diversity_adjusted_score": round(self.diversity_adjusted_score, 8),
            "relaxed_window_constraint": self.relaxed_window_constraint,
        }


@dataclass(frozen=True)
class CadenceMixPlan:
    """Diversified schedule output with exact quota conservation audit fields."""

    requested_k: int
    effective_k: int
    target_quotas: dict[str, int]
    realized_counts: dict[str, int]
    quota_sum_conserved: bool
    max_consecutive_run: int
    window_relaxation_count: int
    shortfall_notes: tuple[str, ...] = field(default_factory=tuple)
    items: tuple[MixedSlotItem, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_k": self.requested_k,
            "effective_k": self.effective_k,
            "target_quotas": dict(self.target_quotas),
            "realized_counts": dict(self.realized_counts),
            "quota_sum_conserved": self.quota_sum_conserved,
            "max_consecutive_run": self.max_consecutive_run,
            "window_relaxation_count": self.window_relaxation_count,
            "shortfall_notes": list(self.shortfall_notes),
            "items": [item.to_dict() for item in self.items],
        }
