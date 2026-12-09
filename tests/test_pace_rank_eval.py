"""Unit tests for pace_rank_eval module."""

import unittest

from velodrome_track_rank.pace_rank_eval import (
    BUCKET_ALL_NEGATIVE,
    BUCKET_EMPTY_PREDICTIONS,
    BUCKET_EMPTY_RELEVANT,
    BUCKET_VALID,
    EvalCaseInput,
    PaceRankEvalService,
    RankEvalError,
    compute_ild_at_k,
    compute_mrr_at_k,
    compute_ndcg_at_k,
)


class TestPaceRankEval(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PaceRankEvalService()

    def test_ideal_ranking_achieves_ndcg_one_and_mrr_one(self) -> None:
        preds = ["S1", "S2", "S3"]
        rel = {"S1": 3.0, "S2": 2.0, "S3": 1.0}
        self.assertAlmostEqual(compute_ndcg_at_k(preds, rel, 3), 1.0, places=6)
        self.assertAlmostEqual(compute_mrr_at_k(preds, rel, 3), 1.0, places=6)

    def test_empty_relevant_set_is_bucketed_without_zero_division(self) -> None:
        case = EvalCaseInput(
            case_id="EMPTY-REL",
            predicted_items=({"slot_id": "S1", "pace_group": "sprint", "zone": "sprinter_lane", "start_min": 480},),
            relevance_by_slot={},
            cutoff_k=5,
        )
        metrics = self.svc.evaluate_case(case)
        self.assertEqual(metrics.bucket_status, BUCKET_EMPTY_RELEVANT)
        self.assertEqual(metrics.ndcg_at_k, 0.0)
        self.assertEqual(metrics.mrr_at_k, 0.0)

    def test_all_negative_bucket_excluded_from_macro_denominator(self) -> None:
        report = self.svc.evaluate_suite(
            [
                {
                    "case_id": "VALID-1",
                    "cutoff_k": 3,
                    "predicted_items": [
                        {"slot_id": "S1", "pace_group": "sprint", "zone": "sprinter_lane", "start_min": 480},
                        {"slot_id": "S2", "pace_group": "pursuit", "zone": "stayer_line", "start_min": 600},
                    ],
                    "relevance_by_slot": {"S1": 2.0, "S2": 1.0},
                },
                {
                    "case_id": "ALL-NEG",
                    "cutoff_k": 3,
                    "predicted_items": [
                        {"slot_id": "S3", "pace_group": "endurance", "zone": "blue_band", "start_min": 720}
                    ],
                    "relevance_by_slot": {"S3": 0.0},
                },
            ]
        )
        self.assertEqual(report.defined_query_count, 1)
        self.assertEqual(report.all_negative_count, 1)
        self.assertAlmostEqual(report.macro_ndcg, 1.0, places=6)
        self.assertEqual(report.case_results[1].bucket_status, BUCKET_ALL_NEGATIVE)

    def test_empty_predictions_with_positive_truth_scores_zero(self) -> None:
        case = EvalCaseInput("EMPTY-PRED", (), {"S1": 2.0}, cutoff_k=3)
        res = self.svc.evaluate_case(case)
        self.assertEqual(res.bucket_status, BUCKET_EMPTY_PREDICTIONS)
        self.assertEqual(res.ndcg_at_k, 0.0)
        self.assertEqual(res.mrr_at_k, 0.0)
        self.assertEqual(res.ild_at_k, 0.0)

    def test_ild_rewards_diverse_pace_groups_and_zones(self) -> None:
        diverse = [
            {"slot_id": "S1", "pace_group": "sprint", "zone": "sprinter_lane", "start_min": 480},
            {"slot_id": "S2", "pace_group": "pursuit", "zone": "stayer_line", "start_min": 600},
            {"slot_id": "S3", "pace_group": "endurance", "zone": "blue_band", "start_min": 720},
        ]
        homogeneous = [
            {"slot_id": "S1", "pace_group": "sprint", "zone": "sprinter_lane", "start_min": 480},
            {"slot_id": "S2", "pace_group": "sprint", "zone": "sprinter_lane", "start_min": 500},
            {"slot_id": "S3", "pace_group": "sprint", "zone": "sprinter_lane", "start_min": 520},
        ]
        self.assertGreater(compute_ild_at_k(diverse, 3), compute_ild_at_k(homogeneous, 3))
        self.assertEqual(compute_ild_at_k(homogeneous, 3), 0.0)

    def test_invalid_cutoff_k_raises_rank_eval_error(self) -> None:
        with self.assertRaises(RankEvalError) as ctx:
            compute_ndcg_at_k(["S1"], {"S1": 1.0}, 0)
        self.assertEqual(ctx.exception.code, "INVALID_CUTOFF_K")


if __name__ == "__main__":
    unittest.main()
