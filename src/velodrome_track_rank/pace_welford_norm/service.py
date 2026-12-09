"""Numerically stable single-pass Welford online reduction and track feature standardization."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from .contracts import (
    TRACK_FEATURE_NAMES,
    NormalizedTrackFeatures,
    TelemetrySample,
    TelemetryValidationError,
    WelfordFeatureSnapshot,
)


class WelfordAccumulator:
    """Single-feature online mean and M2 accumulator preventing catastrophic cancellation."""

    def __init__(self, feature_name: str, eps: float = 1e-8) -> None:
        if eps <= 0.0 or not math.isfinite(eps):
            raise TelemetryValidationError("INVALID_EPS", f"eps must be positive finite, got {eps}")
        self.feature_name = feature_name
        self.eps = float(eps)
        self.count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0

    def update(self, value: float) -> None:
        """Incorporate one finite observation using shifted Welford recurrence."""
        x = float(value)
        if not math.isfinite(x):
            raise TelemetryValidationError(
                "NON_FINITE_TELEMETRY",
                f"feature '{self.feature_name}' received non-finite value {value!r}",
            )
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 = max(0.0, self.m2 + delta * delta2)

    def variance(self, ddof: int = 0) -> float:
        """Return non-negative sample or population variance."""
        if self.count == 0 or self.count <= ddof:
            return 0.0
        return max(0.0, self.m2 / (self.count - ddof))

    def std_dev(self, ddof: int = 0) -> float:
        """Return stabilized standard deviation with eps placed strictly inside sqrt."""
        var = self.variance(ddof=ddof)
        return math.sqrt(var + self.eps)

    def is_constant(self, ddof: int = 0) -> bool:
        """Detect zero-variance / constant feature streams within numerical tolerance."""
        if self.count <= 1:
            return True
        var = self.variance(ddof=ddof)
        return var <= self.eps * 1e-2

    def snapshot(self, ddof: int = 0) -> WelfordFeatureSnapshot:
        var = self.variance(ddof=ddof)
        std = math.sqrt(var + self.eps)
        return WelfordFeatureSnapshot(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=var,
            std_dev=std,
            is_constant=self.is_constant(ddof=ddof),
        )

    def standardize(self, value: float, ddof: int = 0) -> float:
        """Standardize one observation safely without division-by-zero on constant features."""
        x = float(value)
        if not math.isfinite(x):
            raise TelemetryValidationError(
                "NON_FINITE_TELEMETRY",
                f"feature '{self.feature_name}' received non-finite value {value!r}",
            )
        if self.count == 0:
            return 0.0
        var = self.variance(ddof=ddof)
        if var <= self.eps * 1e-2 and abs(x - self.mean) <= math.sqrt(self.eps):
            return 0.0
        denom = math.sqrt(var + self.eps)
        return (x - self.mean) / denom


def merge_welford_accumulators(
    left: WelfordAccumulator,
    right: WelfordAccumulator,
) -> WelfordAccumulator:
    """Combine two independent Welford accumulators using Chan's parallel formula."""
    if left.feature_name != right.feature_name:
        raise TelemetryValidationError(
            "FEATURE_MISMATCH",
            f"cannot merge '{left.feature_name}' with '{right.feature_name}'",
        )
    merged = WelfordAccumulator(left.feature_name, eps=min(left.eps, right.eps))
    if left.count == 0:
        merged.count, merged.mean, merged.m2 = right.count, right.mean, right.m2
        return merged
    if right.count == 0:
        merged.count, merged.mean, merged.m2 = left.count, left.mean, left.m2
        return merged

    total = left.count + right.count
    delta = right.mean - left.mean
    merged.count = total
    merged.mean = left.mean + delta * (right.count / total)
    merged.m2 = max(
        0.0,
        left.m2 + right.m2 + (delta * delta) * (left.count * right.count / total),
    )
    return merged


class TrackWelfordNormalizer:
    """Multi-channel Welford normalizer for track humidity, banking friction, and wear."""

    def __init__(
        self,
        feature_names: Sequence[str] = TRACK_FEATURE_NAMES,
        eps: float = 1e-8,
        ddof: int = 0,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.eps = float(eps)
        self.ddof = int(ddof)
        self._accumulators: dict[str, WelfordAccumulator] = {
            name: WelfordAccumulator(name, eps=self.eps) for name in self.feature_names
        }

    def fit(self, samples: Iterable[TelemetrySample | Mapping[str, Any]]) -> dict[str, WelfordFeatureSnapshot]:
        """Reset and fit single-pass Welford statistics across reference telemetry samples."""
        self._accumulators = {
            name: WelfordAccumulator(name, eps=self.eps) for name in self.feature_names
        }
        return self.partial_fit(samples)

    def partial_fit(
        self,
        samples: Iterable[TelemetrySample | Mapping[str, Any]],
    ) -> dict[str, WelfordFeatureSnapshot]:
        """Incrementally update statistics from additional telemetry rows."""
        for raw in samples:
            sample = self._coerce_sample(raw)
            fmap = sample.as_feature_map()
            for name in self.feature_names:
                self._accumulators[name].update(fmap[name])
        return self.snapshots()

    def snapshots(self) -> dict[str, WelfordFeatureSnapshot]:
        """Return frozen statistical snapshots for all monitored track channels."""
        return {name: acc.snapshot(ddof=self.ddof) for name, acc in self._accumulators.items()}

    def transform_single(self, raw: TelemetrySample | Mapping[str, Any]) -> NormalizedTrackFeatures:
        """Standardize a single slot telemetry record using frozen reference statistics."""
        sample = self._coerce_sample(raw)
        fmap = sample.as_feature_map()
        z_scores: dict[str, float] = {}
        const_names: list[str] = []
        for name in self.feature_names:
            acc = self._accumulators[name]
            z_scores[name] = acc.standardize(fmap[name], ddof=self.ddof)
            if acc.is_constant(ddof=self.ddof):
                const_names.append(name)
        return NormalizedTrackFeatures(
            slot_id=sample.slot_id,
            z_scores=z_scores,
            constant_features=tuple(const_names),
        )

    def transform_batch(
        self,
        samples: Sequence[TelemetrySample | Mapping[str, Any]],
    ) -> tuple[NormalizedTrackFeatures, ...]:
        """Standardize a batch deterministically; output matches single-item calls exactly."""
        return tuple(self.transform_single(item) for item in samples)

    def _coerce_sample(self, raw: TelemetrySample | Mapping[str, Any]) -> TelemetrySample:
        if isinstance(raw, TelemetrySample):
            for name in self.feature_names:
                val = raw.as_feature_map().get(name)
                if val is None or not math.isfinite(float(val)):
                    raise TelemetryValidationError(
                        "NON_FINITE_TELEMETRY",
                        f"slot '{raw.slot_id}' has invalid feature '{name}': {val!r}",
                    )
            return raw
        if not isinstance(raw, Mapping):
            raise TelemetryValidationError("INVALID_TELEMETRY_ROW", "telemetry row must be a mapping")
        missing = [name for name in self.feature_names if name not in raw]
        if missing:
            raise TelemetryValidationError(
                "MISSING_TELEMETRY_FIELDS",
                f"telemetry missing fields: {', '.join(missing)}",
            )
        for name in self.feature_names:
            val = raw[name]
            if isinstance(val, bool):
                raise TelemetryValidationError("INVALID_TELEMETRY_TYPE", f"{name} cannot be boolean")
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise TelemetryValidationError("INVALID_TELEMETRY_TYPE", f"{name} must be numeric") from exc
            if not math.isfinite(fval):
                raise TelemetryValidationError(
                    "NON_FINITE_TELEMETRY",
                    f"slot '{raw.get('slot_id', 'unknown')}' non-finite '{name}'",
                )
        return TelemetrySample.from_mapping(raw)
