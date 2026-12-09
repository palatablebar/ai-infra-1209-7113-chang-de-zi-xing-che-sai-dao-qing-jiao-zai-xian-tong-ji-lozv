"""Public facade for offline velodrome ranking evaluation (NDCG@k, MRR, and ILD)."""

from .contracts import (
    BUCKET_ALL_NEGATIVE,
    BUCKET_EMPTY_PREDICTIONS,
    BUCKET_EMPTY_RELEVANT,
    BUCKET_VALID,
    EvalCaseInput,
    EvalCaseMetrics,
    EvalSuiteReport,
    RankEvalError,
)
from .service import (
    PaceRankEvalService,
    compute_ild_at_k,
    compute_mrr_at_k,
    compute_ndcg_at_k,
)

__all__ = [
    "BUCKET_ALL_NEGATIVE",
    "BUCKET_EMPTY_PREDICTIONS",
    "BUCKET_EMPTY_RELEVANT",
    "BUCKET_VALID",
    "EvalCaseInput",
    "EvalCaseMetrics",
    "EvalSuiteReport",
    "PaceRankEvalService",
    "RankEvalError",
    "compute_ild_at_k",
    "compute_mrr_at_k",
    "compute_ndcg_at_k",
]
