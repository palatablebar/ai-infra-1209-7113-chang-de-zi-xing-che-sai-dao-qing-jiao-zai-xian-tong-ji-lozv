"""Evening-peak reservation coalescing, fairness planning, chunk-invariant scoring, and audit.

Public entry points
-------------------
* :class:`ReservationBatchCoordinator` — execute a coalesced reservation batch with
  per-order pipeline invariance, current-policy maintenance exclusion, bounded memory, and
  journaled batch decisions.
* :class:`ReservationBatchPlanner` / :class:`BatchPlannerConfig` — deterministic cross-group
  packing with short-order wait protection.
* :func:`compare_chunk_variants` — verify shuffled/padded chunk scoring against the full run.
* :func:`build_peak_batch_request` / :func:`generate_peak_orders` — deterministic workloads.
"""

from .contracts import (
    REASON_CROSS_GROUP_COALESCE,
    REASON_SAME_GROUP_COALESCE,
    REASON_SHORT_FAST_LANE,
    REASON_SPLIT_COST_CAP,
    REASON_SPLIT_GROUP_BOUNDARY,
    REASON_SPLIT_ORDER_CAP,
    REASON_SPLIT_SHORT_WAIT_CAP,
    REASON_SOLO,
    SIZE_LONG,
    SIZE_MEDIUM,
    SIZE_SHORT,
    BatchDecision,
    BatchError,
    BatchPlan,
    BatchPlannerConfig,
    BatchRunReport,
    MemoryReport,
    OrderBatchOutcome,
    ReservationOrder,
    classify_size,
)
from .executor import ReservationBatchCoordinator, resolve_maint_windows
from .memory import MemoryMeter, ratio_within_limit
from .planner import ReservationBatchPlanner
from .scoring import (
    build_shuffled_padded_chunks,
    compare_chunk_variants,
    permute_chunk_order,
    split_into_chunks,
)
from .workload import build_peak_batch_request, generate_fuzz_order, generate_peak_orders

# Convenience aliases for callers that prefer the "batch dispatch" vocabulary.
BatchCoordinator = ReservationBatchCoordinator
BatchPlanner = ReservationBatchPlanner
PeakBatchCoordinator = ReservationBatchCoordinator

__all__ = [
    "BatchCoordinator",
    "BatchDecision",
    "BatchError",
    "BatchPlan",
    "BatchPlanner",
    "BatchPlannerConfig",
    "BatchRunReport",
    "MemoryMeter",
    "MemoryReport",
    "OrderBatchOutcome",
    "PeakBatchCoordinator",
    "REASON_CROSS_GROUP_COALESCE",
    "REASON_SAME_GROUP_COALESCE",
    "REASON_SHORT_FAST_LANE",
    "REASON_SOLO",
    "REASON_SPLIT_COST_CAP",
    "REASON_SPLIT_GROUP_BOUNDARY",
    "REASON_SPLIT_ORDER_CAP",
    "REASON_SPLIT_SHORT_WAIT_CAP",
    "ReservationBatchCoordinator",
    "ReservationBatchPlanner",
    "ReservationOrder",
    "SIZE_LONG",
    "SIZE_MEDIUM",
    "SIZE_SHORT",
    "build_peak_batch_request",
    "build_shuffled_padded_chunks",
    "classify_size",
    "compare_chunk_variants",
    "generate_fuzz_order",
    "generate_peak_orders",
    "permute_chunk_order",
    "ratio_within_limit",
    "resolve_maint_windows",
    "split_into_chunks",
]
