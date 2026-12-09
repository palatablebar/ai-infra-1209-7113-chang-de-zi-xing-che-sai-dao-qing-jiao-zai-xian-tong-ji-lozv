"""Parsing, normalization, and safety validation service for velodrome rider requests."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

from .contracts import (
    BIKE_TYPE_ALIASES,
    FITNESS_TIERS,
    PACE_GROUP_ALIASES,
    REJECTED_BIKE_TYPES,
    PrepIssue,
    RiderBatchPrepResult,
    RiderBookingRequest,
    RiderContextProfile,
    RiderPrepValidationError,
)

_TIME_RANGE_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*[-~]\s*(\d{1,2}):(\d{2})\s*$")


def _parse_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise RiderPrepValidationError("INVALID_NUMBER", f"{field_name} cannot be boolean", field_name)
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise RiderPrepValidationError("INVALID_NUMBER", f"{field_name} must be numeric", field_name) from exc
    if not math.isfinite(parsed):
        raise RiderPrepValidationError("NON_FINITE_NUMBER", f"{field_name} must be finite", field_name)
    return parsed


def _parse_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise RiderPrepValidationError("INVALID_INT", f"{field_name} cannot be boolean", field_name)
    try:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("non-integer float")
        return int(value)
    except (TypeError, ValueError) as exc:
        raise RiderPrepValidationError("INVALID_INT", f"{field_name} must be an integer", field_name) from exc


def _parse_hhmm_window(window_str: str) -> tuple[int, int]:
    match = _TIME_RANGE_RE.match(window_str)
    if not match:
        raise RiderPrepValidationError(
            "INVALID_WINDOW_FORMAT",
            f"preferred_window '{window_str}' must match HH:MM-HH:MM",
            "preferred_window",
        )
    sh, sm, eh, em = (int(group) for group in match.groups())
    if sh > 24 or eh > 24 or sm >= 60 or em >= 60:
        raise RiderPrepValidationError(
            "INVALID_WINDOW_CLOCK",
            f"clock digits out of range in '{window_str}'",
            "preferred_window",
        )
    start_min = sh * 60 + sm
    end_min = eh * 60 + em
    return start_min, end_min


class RiderContextPrepService:
    """Validates and normalizes rider track booking inputs into safe profiles."""

    def __init__(
        self,
        min_bank_deg: float = 15.0,
        max_bank_deg: float = 52.0,
        min_tire_mm: float = 18.0,
        max_tire_mm: float = 28.0,
        min_psi: float = 95.0,
        max_psi: float = 205.0,
    ) -> None:
        self.min_bank_deg = min_bank_deg
        self.max_bank_deg = max_bank_deg
        self.min_tire_mm = min_tire_mm
        self.max_tire_mm = max_tire_mm
        self.min_psi = min_psi
        self.max_psi = max_psi

    def parse_raw_payload(self, payload: Mapping[str, Any]) -> RiderContextProfile:
        """Convert an untrusted JSON mapping into a validated RiderContextProfile."""
        if not isinstance(payload, Mapping):
            raise RiderPrepValidationError("INVALID_PAYLOAD", "rider payload must be a JSON object")

        rider_id = str(payload.get("rider_id", "")).strip()
        if not rider_id:
            raise RiderPrepValidationError("MISSING_RIDER_ID", "rider_id is required", "rider_id")

        raw_bike = str(payload.get("bike_type", "")).strip().lower().replace("-", "_").replace(" ", "_")
        if raw_bike in REJECTED_BIKE_TYPES:
            raise RiderPrepValidationError(
                "UNSAFE_BIKE_TYPE",
                f"bike_type '{raw_bike}' is prohibited on banked wooden tracks",
                "bike_type",
            )
        if raw_bike not in BIKE_TYPE_ALIASES:
            raise RiderPrepValidationError(
                "UNKNOWN_BIKE_TYPE",
                f"unsupported bike_type '{payload.get('bike_type', '')}'",
                "bike_type",
            )
        bike_type = BIKE_TYPE_ALIASES[raw_bike]

        max_bank = _parse_finite_float(payload.get("max_bank_deg"), "max_bank_deg")
        if max_bank < self.min_bank_deg or max_bank > self.max_bank_deg:
            raise RiderPrepValidationError(
                "BANK_TOLERANCE_OUT_OF_RANGE",
                f"max_bank_deg={max_bank} must lie in [{self.min_bank_deg}, {self.max_bank_deg}]",
                "max_bank_deg",
            )

        raw_pace = str(payload.get("target_pace_group", "")).strip().lower().replace("-", "_").replace(" ", "_")
        if raw_pace not in PACE_GROUP_ALIASES:
            raise RiderPrepValidationError(
                "UNKNOWN_PACE_GROUP",
                f"unsupported target_pace_group '{payload.get('target_pace_group', '')}'",
                "target_pace_group",
            )
        pace_group = PACE_GROUP_ALIASES[raw_pace]

        start_min, end_min = self._extract_window(payload)
        if start_min < 0 or end_min > 1440 or start_min >= end_min:
            raise RiderPrepValidationError(
                "INVALID_HALF_OPEN_WINDOW",
                f"preferred window [{start_min}, {end_min}) must satisfy 0 <= start < end <= 1440",
                "preferred_window",
            )

        raw_tier = str(payload.get("fitness_tier", "competitive")).strip().lower()
        if raw_tier not in FITNESS_TIERS:
            raise RiderPrepValidationError(
                "UNKNOWN_FITNESS_TIER",
                f"unsupported fitness_tier '{raw_tier}'",
                "fitness_tier",
            )
        fitness_factor = FITNESS_TIERS[raw_tier]

        tire_mm = _parse_finite_float(payload.get("tire_width_mm", 23.0), "tire_width_mm")
        if tire_mm < self.min_tire_mm or tire_mm > self.max_tire_mm:
            raise RiderPrepValidationError(
                "UNSAFE_TIRE_WIDTH",
                f"tire_width_mm={tire_mm} outside track tubular range [{self.min_tire_mm}, {self.max_tire_mm}]",
                "tire_width_mm",
            )

        tire_psi = _parse_finite_float(payload.get("tire_pressure_psi", 135.0), "tire_pressure_psi")
        if tire_psi < self.min_psi or tire_psi > self.max_psi:
            raise RiderPrepValidationError(
                "UNSAFE_TIRE_PRESSURE",
                f"tire_pressure_psi={tire_psi} outside track range [{self.min_psi}, {self.max_psi}]",
                "tire_pressure_psi",
            )

        top_k = _parse_int(payload.get("top_k", 8), "top_k")
        if top_k < 1 or top_k > 50:
            raise RiderPrepValidationError("INVALID_TOP_K", f"top_k={top_k} must lie in [1, 50]", "top_k")

        warnings = self._collect_advisories(
            bike_type=bike_type,
            pace_group=pace_group,
            max_bank=max_bank,
            fitness_tier=raw_tier,
            tire_psi=tire_psi,
        )
        req = RiderBookingRequest(
            rider_id=rider_id,
            bike_type=bike_type,
            max_bank_deg=round(max_bank, 3),
            target_pace_group=pace_group,
            preferred_start_min=start_min,
            preferred_end_min=end_min,
            fitness_tier=raw_tier,
            tire_width_mm=round(tire_mm, 2),
            tire_pressure_psi=round(tire_psi, 2),
            top_k=top_k,
            raw_metadata=dict(payload.get("metadata", {})) if isinstance(payload.get("metadata"), Mapping) else {},
        )
        return RiderContextProfile(
            rider_id=req.rider_id,
            bike_type=req.bike_type,
            max_bank_deg=req.max_bank_deg,
            target_pace_group=req.target_pace_group,
            preferred_start_min=req.preferred_start_min,
            preferred_end_min=req.preferred_end_min,
            fitness_tier=req.fitness_tier,
            fitness_factor=fitness_factor,
            tire_width_mm=req.tire_width_mm,
            tire_pressure_psi=req.tire_pressure_psi,
            top_k=req.top_k,
            warnings=warnings,
        )

    def _extract_window(self, payload: Mapping[str, Any]) -> tuple[int, int]:
        if "preferred_start_min" in payload and "preferred_end_min" in payload:
            return (
                _parse_int(payload["preferred_start_min"], "preferred_start_min"),
                _parse_int(payload["preferred_end_min"], "preferred_end_min"),
            )
        win = payload.get("preferred_window")
        if isinstance(win, str):
            return _parse_hhmm_window(win)
        if isinstance(win, Mapping):
            if "start_min" in win and "end_min" in win:
                return (
                    _parse_int(win["start_min"], "preferred_window.start_min"),
                    _parse_int(win["end_min"], "preferred_window.end_min"),
                )
        if isinstance(win, Sequence) and not isinstance(win, (str, bytes)) and len(win) == 2:
            return (
                _parse_int(win[0], "preferred_window[0]"),
                _parse_int(win[1], "preferred_window[1]"),
            )
        raise RiderPrepValidationError(
            "MISSING_WINDOW",
            "preferred_window or preferred_start_min/preferred_end_min is required",
            "preferred_window",
        )

    def _collect_advisories(
        self,
        *,
        bike_type: str,
        pace_group: str,
        max_bank: float,
        fitness_tier: str,
        tire_psi: float,
    ) -> tuple[str, ...]:
        notes: list[str] = []
        if fitness_tier == "novice" and max_bank > 38.0:
            notes.append("NOVICE_HIGH_BANK_ADVISORY")
        if bike_type == "pursuit_aero" and pace_group == "sprint":
            notes.append("AERO_BARS_SPRINT_PACE_ADVISORY")
        if tire_psi < 110.0:
            notes.append("LOW_TUBULAR_PRESSURE_ADVISORY")
        return tuple(notes)

    def prepare_batch(self, payloads: Sequence[Mapping[str, Any]]) -> RiderBatchPrepResult:
        """Normalize a batch of rider payloads, isolating malformed entries with reason codes."""
        accepted: list[RiderContextProfile] = []
        rejected: list[PrepIssue] = []
        for idx, item in enumerate(payloads):
            rider_hint = (
                str(item.get("rider_id", f"row_{idx}"))
                if isinstance(item, Mapping)
                else f"row_{idx}"
            )
            try:
                accepted.append(self.parse_raw_payload(item))
            except RiderPrepValidationError as exc:
                rejected.append(
                    PrepIssue(
                        rider_id=rider_hint or f"row_{idx}",
                        code=exc.code,
                        field_name=exc.field_name,
                        detail=str(exc),
                    )
                )
        return RiderBatchPrepResult(accepted=tuple(accepted), rejected=tuple(rejected))
