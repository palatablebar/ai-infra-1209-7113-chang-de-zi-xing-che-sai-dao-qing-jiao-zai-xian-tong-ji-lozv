"""Typed contracts and domain constants for rider booking context preparation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALID_PACE_GROUPS: tuple[str, ...] = ("sprint", "pursuit", "endurance")

PACE_GROUP_ALIASES: dict[str, str] = {
    "sprint": "sprint",
    "flying_200": "sprint",
    "keirin": "sprint",
    "kilo": "sprint",
    "pursuit": "pursuit",
    "team_pursuit": "pursuit",
    "individual_pursuit": "pursuit",
    "ip": "pursuit",
    "tp": "pursuit",
    "endurance": "endurance",
    "scratch": "endurance",
    "tempo": "endurance",
    "points": "endurance",
    "madison": "endurance",
}

BIKE_TYPE_ALIASES: dict[str, str] = {
    "track_fixed": "track_fixed",
    "fixed_gear": "track_fixed",
    "sprint_carbon": "sprint_carbon",
    "carbon_sprint": "sprint_carbon",
    "pursuit_aero": "pursuit_aero",
    "tt_track": "pursuit_aero",
    "keirin_steel": "keirin_steel",
    "njs_steel": "keirin_steel",
}

REJECTED_BIKE_TYPES: frozenset[str] = frozenset({
    "road_freewheel",
    "road_disc",
    "gravel",
    "mtb",
    "ebike",
    "fixie_brake",
})

FITNESS_TIERS: dict[str, float] = {
    "elite": 1.0,
    "competitive": 0.82,
    "club": 0.64,
    "novice": 0.45,
}


class RiderPrepValidationError(ValueError):
    """Raised when a rider booking request fails structural or track safety rules."""

    def __init__(self, code: str, message: str, field_name: str = "") -> None:
        self.code = code
        self.field_name = field_name
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class PrepIssue:
    """Structured rejection or warning code recorded during rider context parsing."""

    rider_id: str
    code: str
    field_name: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "rider_id": self.rider_id,
            "code": self.code,
            "field": self.field_name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RiderBookingRequest:
    """Raw booking payload submitted by a track cyclist or scheduling desk."""

    rider_id: str
    bike_type: str
    max_bank_deg: float
    target_pace_group: str
    preferred_start_min: int
    preferred_end_min: int
    fitness_tier: str = "competitive"
    tire_width_mm: float = 23.0
    tire_pressure_psi: float = 135.0
    top_k: int = 8
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RiderContextProfile:
    """Normalized and safety-checked rider context ready for feature ranking."""

    rider_id: str
    bike_type: str
    max_bank_deg: float
    target_pace_group: str
    preferred_start_min: int
    preferred_end_min: int
    fitness_tier: str
    fitness_factor: float
    tire_width_mm: float
    tire_pressure_psi: float
    top_k: int
    warnings: tuple[str, ...] = ()

    @property
    def preferred_duration_min(self) -> int:
        return self.preferred_end_min - self.preferred_start_min

    def to_dict(self) -> dict[str, Any]:
        return {
            "rider_id": self.rider_id,
            "bike_type": self.bike_type,
            "max_bank_deg": self.max_bank_deg,
            "target_pace_group": self.target_pace_group,
            "preferred_start_min": self.preferred_start_min,
            "preferred_end_min": self.preferred_end_min,
            "fitness_tier": self.fitness_tier,
            "fitness_factor": self.fitness_factor,
            "tire_width_mm": self.tire_width_mm,
            "tire_pressure_psi": self.tire_pressure_psi,
            "top_k": self.top_k,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class RiderBatchPrepResult:
    """Batch normalization output separating valid rider contexts from quarantined entries."""

    accepted: tuple[RiderContextProfile, ...]
    rejected: tuple[PrepIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted_count": len(self.accepted),
            "rejected_count": len(self.rejected),
            "accepted": [item.to_dict() for item in self.accepted],
            "rejected": [issue.to_dict() for issue in self.rejected],
        }
