"""Contracts for bank-angle safety scoring, calibration, and free-energy OOD gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


class BankRankingError(ValueError):
    """Raised when scoring inputs or calibration parameters violate numerical invariants."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class TrackSlotCandidate:
    """Candidate indoor velodrome session slot with physical geometry and surface metrics."""

    slot_id: str
    pace_group: str
    zone: str
    start_min: int
    end_min: int
    bank_angle_deg: float
    track_humidity_pct: float
    bank_friction_mu: float
    lane_speed_kph: float
    plank_wear_idx: float
    air_density_kgm3: float
    lead_hours: float = 1.0
    base_logit_bias: float = 0.0

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "TrackSlotCandidate":
        return cls(
            slot_id=str(raw["slot_id"]).strip(),
            pace_group=str(raw["pace_group"]).strip().lower(),
            zone=str(raw.get("zone", "blue_band")).strip().lower(),
            start_min=int(raw["start_min"]),
            end_min=int(raw["end_min"]),
            bank_angle_deg=float(raw["bank_angle_deg"]),
            track_humidity_pct=float(raw["track_humidity_pct"]),
            bank_friction_mu=float(raw["bank_friction_mu"]),
            lane_speed_kph=float(raw["lane_speed_kph"]),
            plank_wear_idx=float(raw["plank_wear_idx"]),
            air_density_kgm3=float(raw["air_density_kgm3"]),
            lead_hours=float(raw.get("lead_hours", 1.0)),
            base_logit_bias=float(raw.get("base_logit_bias", 0.0)),
        )


@dataclass(frozen=True)
class RankPolicyWeights:
    """Calibrated scoring weights and OOD thresholds derived from active vault policy."""

    temperature: float = 1.35
    max_free_energy: float = -0.25
    min_rubber_grip_mu: float = 0.42
    max_z_magnitude: float = 8.0
    grip_z: float = 1.45
    humidity_z: float = -0.65
    speed_z: float = 1.15
    wear_z: float = -0.95
    bank_margin: float = 1.30
    pace_match: float = 1.85

    @classmethod
    def from_policy_dict(cls, policy: Mapping[str, Any]) -> "RankPolicyWeights":
        fw = policy.get("feature_weights", {})
        return cls(
            temperature=float(policy.get("temperature", 1.35)),
            max_free_energy=float(policy.get("max_free_energy", -0.25)),
            min_rubber_grip_mu=float(policy.get("min_rubber_grip_mu", 0.42)),
            max_z_magnitude=float(policy.get("max_z_magnitude", 8.0)),
            grip_z=float(fw.get("grip_z", 1.45)),
            humidity_z=float(fw.get("humidity_z", -0.65)),
            speed_z=float(fw.get("speed_z", 1.15)),
            wear_z=float(fw.get("wear_z", -0.95)),
            bank_margin=float(fw.get("bank_margin", 1.30)),
            pace_match=float(fw.get("pace_match", 1.85)),
        )


@dataclass(frozen=True)
class RankedTrackSlot:
    """Scored track slot carrying raw logit, calibrated probability, and safety verdict."""

    slot_id: str
    pace_group: str
    zone: str
    start_min: int
    end_min: int
    bank_angle_deg: float
    lead_hours: float
    raw_logit: float
    calibrated_prob: float
    safety_eligible: bool
    rejection_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "pace_group": self.pace_group,
            "zone": self.zone,
            "start_min": self.start_min,
            "end_min": self.end_min,
            "bank_angle_deg": self.bank_angle_deg,
            "lead_hours": self.lead_hours,
            "raw_logit": round(self.raw_logit, 8),
            "calibrated_prob": round(self.calibrated_prob, 8),
            "safety_eligible": self.safety_eligible,
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class BankSafetyRankResult:
    """Full scoring result with free-energy OOD verdict and cache/config provenance."""

    rider_id: str
    config_hash: str
    temperature: float
    free_energy: float
    ood_rejected: bool
    ood_reasons: tuple[str, ...]
    cache_hit: bool
    ranked_slots: tuple[RankedTrackSlot, ...]
    blocked_slots: tuple[RankedTrackSlot, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rider_id": self.rider_id,
            "config_hash": self.config_hash,
            "temperature": self.temperature,
            "free_energy": round(self.free_energy, 8),
            "ood_rejected": self.ood_rejected,
            "ood_reasons": list(self.ood_reasons),
            "cache_hit": self.cache_hit,
            "ranked_slots": [slot.to_dict() for slot in self.ranked_slots],
            "blocked_slots": [slot.to_dict() for slot in self.blocked_slots],
        }
