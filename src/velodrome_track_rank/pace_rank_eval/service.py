"""Offline ranking metric computation (NDCG@k, MRR, ILD) with empty-positive safety."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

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


def compute_ndcg_at_k(
    predicted_slot_ids: Sequence[str],
    relevance_by_slot: Mapping[str, float],
    k: int,
) -> float:
    """Compute NDCG@k safely; returns 0.0 when ideal DCG is zero."""
    if k < 1:
        raise RankEvalError("INVALID_CUTOFF_K", f"k must be >= 1, got {k}")
    positives = sorted((float(v) for v in relevance_by_slot.values() if float(v) > 0.0), reverse=True)
    if not positives:
        return 0.0
    ideal_gains = positives[:k]
    idcg = math.fsum(((2.0 ** rel) - 1.0) / math.log2(idx + 2.0) for idx, rel in enumerate(ideal_gains))
    if idcg <= 0.0:
        return 0.0

    dcg = 0.0
    seen: set[str] = set()
    for idx, slot_id in enumerate(predicted_slot_ids[:k]):
        if slot_id in seen:
            continue
        seen.add(slot_id)
        rel = max(0.0, float(relevance_by_slot.get(slot_id, 0.0)))
        if rel > 0.0:
            dcg += ((2.0 ** rel) - 1.0) / math.log2(idx + 2.0)
    return min(1.0, dcg / idcg)


def compute_mrr_at_k(
    predicted_slot_ids: Sequence[str],
    relevance_by_slot: Mapping[str, float],
    k: int,
) -> float:
    """Compute Mean Reciprocal Rank@k for first positive relevance slot."""
    if k < 1:
        raise RankEvalError("INVALID_CUTOFF_K", f"k must be >= 1, got {k}")
    for idx, slot_id in enumerate(predicted_slot_ids[:k], start=1):
        if float(relevance_by_slot.get(slot_id, 0.0)) > 0.0:
            return 1.0 / float(idx)
    return 0.0


def _slot_pair_dissimilarity(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    """Compute normalized attribute dissimilarity across pace_group, zone, and time bucket."""
    diff = 0.0
    if str(left.get("pace_group", "")).lower() != str(right.get("pace_group", "")).lower():
        diff += 0.55
    if str(left.get("zone", "")).lower() != str(right.get("zone", "")).lower():
        diff += 0.25
    l_start = int(left.get("start_min", 0)) // 120
    r_start = int(right.get("start_min", 0)) // 120
    if l_start != r_start:
        diff += 0.20
    return min(1.0, diff)


def compute_ild_at_k(predicted_items: Sequence[Mapping[str, Any]], k: int) -> float:
    """Compute Intra-List Diversity across top-k items; returns 0.0 for fewer than 2 items."""
    if k < 1:
        raise RankEvalError("INVALID_CUTOFF_K", f"k must be >= 1, got {k}")
    top = list(predicted_items[:k])
    n = len(top)
    if n < 2:
        return 0.0
    pair_sum = 0.0
    pair_count = 0
    for i in range(n):
        for j in range(i + 1, n):
            pair_sum += _slot_pair_dissimilarity(top[i], top[j])
            pair_count += 1
    return pair_sum / pair_count if pair_count > 0 else 0.0


class PaceRankEvalService:
    """Evaluates ranking quality and diversity while guarding empty/all-negative edge buckets."""

    def evaluate_case(self, case: EvalCaseInput) -> EvalCaseMetrics:
        """Evaluate a single query case and assign an explicit bucket status code."""
        positive_count = sum(1 for val in case.relevance_by_slot.values() if float(val) > 0.0)
        pred_ids = [str(item.get("slot_id", "")).strip() for item in case.predicted_items]
        pred_count = len(pred_ids)
        ild = compute_ild_at_k(case.predicted_items, case.cutoff_k)

        if not case.relevance_by_slot:
            return EvalCaseMetrics(
                case_id=case.case_id,
                bucket_status=BUCKET_EMPTY_RELEVANT,
                ndcg_at_k=0.0,
                mrr_at_k=0.0,
                ild_at_k=ild,
                cutoff_k=case.cutoff_k,
                positive_ground_truth_count=0,
                predicted_count=pred_count,
            )

        if positive_count == 0:
            return EvalCaseMetrics(
                case_id=case.case_id,
                bucket_status=BUCKET_ALL_NEGATIVE,
                ndcg_at_k=0.0,
                mrr_at_k=0.0,
                ild_at_k=ild,
                cutoff_k=case.cutoff_k,
                positive_ground_truth_count=0,
                predicted_count=pred_count,
            )

        if pred_count == 0:
            return EvalCaseMetrics(
                case_id=case.case_id,
                bucket_status=BUCKET_EMPTY_PREDICTIONS,
                ndcg_at_k=0.0,
                mrr_at_k=0.0,
                ild_at_k=0.0,
                cutoff_k=case.cutoff_k,
                positive_ground_truth_count=positive_count,
                predicted_count=0,
            )

        ndcg = compute_ndcg_at_k(pred_ids, case.relevance_by_slot, case.cutoff_k)
        mrr = compute_mrr_at_k(pred_ids, case.relevance_by_slot, case.cutoff_k)
        return EvalCaseMetrics(
            case_id=case.case_id,
            bucket_status=BUCKET_VALID,
            ndcg_at_k=ndcg,
            mrr_at_k=mrr,
            ild_at_k=ild,
            cutoff_k=case.cutoff_k,
            positive_ground_truth_count=positive_count,
            predicted_count=pred_count,
        )

    def evaluate_suite(self, raw_cases: Sequence[EvalCaseInput | Mapping[str, Any]]) -> EvalSuiteReport:
        """Evaluate a full suite of cases; macro metrics exclude undefined empty/all-negative buckets."""
        if not raw_cases:
            return EvalSuiteReport(
                total_cases=0,
                defined_query_count=0,
                empty_relevant_count=0,
                all_negative_count=0,
                empty_predictions_count=0,
                macro_ndcg=0.0,
                macro_mrr=0.0,
                mean_ild=0.0,
                case_results=(),
            )

        results: list[EvalCaseMetrics] = []
        for item in raw_cases:
            case = item if isinstance(item, EvalCaseInput) else EvalCaseInput.from_mapping(item)
            results.append(self.evaluate_case(case))

        defined = [
            r for r in results
            if r.bucket_status in {BUCKET_VALID, BUCKET_EMPTY_PREDICTIONS}
        ]
        empty_rel = sum(1 for r in results if r.bucket_status == BUCKET_EMPTY_RELEVANT)
        all_neg = sum(1 for r in results if r.bucket_status == BUCKET_ALL_NEGATIVE)
        empty_pred = sum(1 for r in results if r.bucket_status == BUCKET_EMPTY_PREDICTIONS)

        if defined:
            macro_ndcg = math.fsum(r.ndcg_at_k for r in defined) / len(defined)
            macro_mrr = math.fsum(r.mrr_at_k for r in defined) / len(defined)
        else:
            macro_ndcg = 0.0
            macro_mrr = 0.0

        ild_defined = [r for r in results if r.predicted_count >= 2]
        mean_ild = math.fsum(r.ild_at_k for r in ild_defined) / len(ild_defined) if ild_defined else 0.0

        return EvalSuiteReport(
            total_cases=len(results),
            defined_query_count=len(defined),
            empty_relevant_count=empty_rel,
            all_negative_count=all_neg,
            empty_predictions_count=empty_pred,
            macro_ndcg=macro_ndcg,
            macro_mrr=macro_mrr,
            mean_ild=mean_ild,
            case_results=tuple(results),
        )
