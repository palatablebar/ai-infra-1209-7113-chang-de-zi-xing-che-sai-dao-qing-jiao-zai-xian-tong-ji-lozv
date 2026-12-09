"""Contracts for offline velodrome ranking evaluation and empty/all-negative bucket safety."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

BUCKET_VALID = "VALID"
BUCKET_EMPTY_RELEVANT = "EMPTY_RELEVANT_SET"
BUCKET_ALL_NEGATIVE = "ALL_NEGATIVE_BUCKET"
BUCKET_EMPTY_PREDICTIONS = "EMPTY_PREDICTIONS"


class RankEvalError(ValueError):
    """Raised when evaluation input cases or cutoff k violate contract rules."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class EvalCaseInput:
    """Single rider session ranking query for offline metric computation."""

    case_id: str
    predicted_items: tuple[dict[str, Any], ...]
    relevance_by_slot: dict[str, float]
    cutoff_k: int = 5

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "EvalCaseInput":
        case_id = str(raw.get("case_id", "")).strip()
        if not case_id:
            raise RankEvalError("MISSING_CASE_ID", "evaluation case_id is required")
        preds = tuple(dict(item) for item in raw.get("predicted_items", ()))
        raw_rel = raw.get("relevance_by_slot", {})
        if not isinstance(raw_rel, Mapping):
            raise RankEvalError("INVALID_RELEVANCE_MAP", "relevance_by_slot must be a mapping")
        rel_map = {str(k): float(v) for k, v in raw_rel.items()}
        k = int(raw.get("cutoff_k", 5))
        if k < 1:
            raise RankEvalError("INVALID_CUTOFF_K", f"cutoff_k must be >= 1, got {k}")
        return cls(
            case_id=case_id,
            predicted_items=preds,
            relevance_by_slot=rel_map,
            cutoff_k=k,
        )


@dataclass(frozen=True)
class EvalCaseMetrics:
    """Per-query metric outcome with explicit degenerate bucket status code."""

    case_id: str
    bucket_status: str
    ndcg_at_k: float
    mrr_at_k: float
    ild_at_k: float
    cutoff_k: int
    positive_ground_truth_count: int
    predicted_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "bucket_status": self.bucket_status,
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "mrr_at_k": round(self.mrr_at_k, 6),
            "ild_at_k": round(self.ild_at_k, 6),
            "cutoff_k": self.cutoff_k,
            "positive_ground_truth_count": self.positive_ground_truth_count,
            "predicted_count": self.predicted_count,
        }


@dataclass(frozen=True)
class EvalSuiteReport:
    """Aggregated offline evaluation metrics separating defined queries from empty-positive buckets."""

    total_cases: int
    defined_query_count: int
    empty_relevant_count: int
    all_negative_count: int
    empty_predictions_count: int
    macro_ndcg: float
    macro_mrr: float
    mean_ild: float
    case_results: tuple[EvalCaseMetrics, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "defined_query_count": self.defined_query_count,
            "empty_relevant_count": self.empty_relevant_count,
            "all_negative_count": self.all_negative_count,
            "empty_predictions_count": self.empty_predictions_count,
            "macro_ndcg": round(self.macro_ndcg, 6),
            "macro_mrr": round(self.macro_mrr, 6),
            "mean_ild": round(self.mean_ild, 6),
            "case_results": [item.to_dict() for item in self.case_results],
        }
