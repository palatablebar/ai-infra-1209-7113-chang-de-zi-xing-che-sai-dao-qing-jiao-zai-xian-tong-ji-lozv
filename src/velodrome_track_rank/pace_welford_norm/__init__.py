"""Public facade for Welford online feature normalization on track telemetry."""

from .contracts import (
    TRACK_FEATURE_NAMES,
    NormalizedTrackFeatures,
    TelemetrySample,
    TelemetryValidationError,
    WelfordFeatureSnapshot,
)
from .service import (
    TrackWelfordNormalizer,
    WelfordAccumulator,
    merge_welford_accumulators,
)

__all__ = [
    "NormalizedTrackFeatures",
    "TRACK_FEATURE_NAMES",
    "TelemetrySample",
    "TelemetryValidationError",
    "TrackWelfordNormalizer",
    "WelfordAccumulator",
    "WelfordFeatureSnapshot",
    "merge_welford_accumulators",
]
