"""Contracts for single-pass Welford track telemetry mean/variance standardization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

TRACK_FEATURE_NAMES: tuple[str, ...] = (
    "track_humidity_pct",
    "bank_friction_mu",
    "lane_speed_kph",
    "plank_wear_idx",
    "air_density_kgm3",
)


class TelemetryValidationError(ValueError):
    """Raised when track sensor telemetry contains non-finite values or missing features."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class TelemetrySample:
    """Single slot telemetry measurement across environmental and surface friction channels."""

    slot_id: str
    track_humidity_pct: float
    bank_friction_mu: float
    lane_speed_kph: float
    plank_wear_idx: float
    air_density_kgm3: float

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "TelemetrySample":
        slot_id = str(raw.get("slot_id", "unknown")).strip() or "unknown"
        return cls(
            slot_id=slot_id,
            track_humidity_pct=float(raw["track_humidity_pct"]),
            bank_friction_mu=float(raw["bank_friction_mu"]),
            lane_speed_kph=float(raw["lane_speed_kph"]),
            plank_wear_idx=float(raw["plank_wear_idx"]),
            air_density_kgm3=float(raw["air_density_kgm3"]),
        )

    def as_feature_map(self) -> dict[str, float]:
        return {
            "track_humidity_pct": self.track_humidity_pct,
            "bank_friction_mu": self.bank_friction_mu,
            "lane_speed_kph": self.lane_speed_kph,
            "plank_wear_idx": self.plank_wear_idx,
            "air_density_kgm3": self.air_density_kgm3,
        }


@dataclass(frozen=True)
class WelfordFeatureSnapshot:
    """Frozen single-feature statistics produced by single-pass Welford reduction."""

    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_dev: float
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "std_dev": self.std_dev,
            "is_constant": self.is_constant,
        }


@dataclass(frozen=True)
class NormalizedTrackFeatures:
    """Standardized z-score vector for a candidate track slot."""

    slot_id: str
    z_scores: dict[str, float]
    constant_features: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "z_scores": dict(self.z_scores),
            "constant_features": list(self.constant_features),
        }
