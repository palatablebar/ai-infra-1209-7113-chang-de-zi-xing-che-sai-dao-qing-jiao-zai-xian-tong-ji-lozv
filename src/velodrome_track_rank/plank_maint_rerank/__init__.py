"""Public facade for half-open maintenance window filtering and batch-invariant reranking."""

from .contracts import (
    BatchRerankItem,
    MaintFilterError,
    MaintRerankResult,
    MaintWindow,
    RerankedTrackSlot,
)
from .service import (
    MaintRerankCache,
    PlankMaintRerankService,
    intervals_overlap_half_open,
    merge_maint_windows,
)

__all__ = [
    "BatchRerankItem",
    "MaintFilterError",
    "MaintRerankCache",
    "MaintRerankResult",
    "MaintWindow",
    "PlankMaintRerankService",
    "RerankedTrackSlot",
    "intervals_overlap_half_open",
    "merge_maint_windows",
]
