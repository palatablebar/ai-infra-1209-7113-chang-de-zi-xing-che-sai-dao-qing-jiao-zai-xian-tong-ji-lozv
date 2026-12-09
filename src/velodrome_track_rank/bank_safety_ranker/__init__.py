"""Public facade for bank-angle safety scoring, LogSumExp calibration, and OOD rejection."""

from .contracts import (
    BankRankingError,
    BankSafetyRankResult,
    RankPolicyWeights,
    RankedTrackSlot,
    TrackSlotCandidate,
)
from .service import (
    BankSafetyRankerService,
    ScoreCalibrationCache,
    compute_expected_calibration_error,
    helmholtz_free_energy,
    stable_log_sum_exp,
    temperature_scaled_softmax,
)

__all__ = [
    "BankRankingError",
    "BankSafetyRankResult",
    "BankSafetyRankerService",
    "RankPolicyWeights",
    "RankedTrackSlot",
    "ScoreCalibrationCache",
    "TrackSlotCandidate",
    "compute_expected_calibration_error",
    "helmholtz_free_energy",
    "stable_log_sum_exp",
    "temperature_scaled_softmax",
]
