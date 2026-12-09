"""Unit tests for plank_maint_rerank module."""

import unittest

from velodrome_track_rank.plank_maint_rerank import (
    BatchRerankItem,
    MaintFilterError,
    MaintWindow,
    PlankMaintRerankService,
    intervals_overlap_half_open,
)


class TestPlankMaintRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PlankMaintRerankService()

    def test_half_open_boundary_adjacent_slots_preserved(self) -> None:
        windows = [
            MaintWindow("MW-1", start_min=540, end_min=600, zone="all", activity="pine_plank_sanding"),
        ]
        items = [
            BatchRerankItem("BEFORE", "sprint", "sprinter_lane", 480, 540, 1.0, 0.80, True),
            BatchRerankItem("OVERLAP", "pursuit", "stayer_line", 540, 600, 1.0, 0.90, True),
            BatchRerankItem("PARTIAL", "pursuit", "stayer_line", 570, 630, 1.0, 0.85, True),
            BatchRerankItem("AFTER", "endurance", "blue_band", 600, 660, 1.0, 0.70, True),
        ]
        res = self.svc.rerank_single("req-boundary", items, windows, decay_lambda=0.05, config_hash="cfg-1")
        kept_ids = [s.slot_id for s in res.kept_slots]
        excluded_ids = [e["slot_id"] for e in res.excluded_slots]
        self.assertEqual(kept_ids, ["BEFORE", "AFTER"])
        self.assertEqual(excluded_ids, ["OVERLAP", "PARTIAL"])
        self.assertFalse(intervals_overlap_half_open(480, 540, 540, 600))
        self.assertFalse(intervals_overlap_half_open(540, 600, 600, 660))
        self.assertTrue(intervals_overlap_half_open(539, 541, 540, 600))

    def test_zone_scoped_maintenance_only_blocks_matching_zone(self) -> None:
        windows = [
            MaintWindow("MW-SPRINTER", start_min=600, end_min=660, zone="sprinter_lane", activity="resin_patch"),
        ]
        items = [
            BatchRerankItem("SPR", "sprint", "sprinter_lane", 600, 660, 1.0, 0.90, True),
            BatchRerankItem("END", "endurance", "blue_band", 600, 660, 1.0, 0.75, True),
        ]
        res = self.svc.rerank_single("req-zone", items, windows, decay_lambda=0.05, config_hash="cfg-1")
        self.assertEqual([s.slot_id for s in res.kept_slots], ["END"])
        self.assertEqual(res.excluded_slots[0]["slot_id"], "SPR")

    def test_mixed_length_padded_batch_invariance_within_1e6(self) -> None:
        windows = [MaintWindow("MW-1", 840, 900, "all", "sanding")]
        short_req = [
            BatchRerankItem("A1", "sprint", "sprinter_lane", 480, 540, 0.5, 0.65, True),
            BatchRerankItem("A2", "pursuit", "stayer_line", 600, 660, 3.0, 0.85, True),
        ]
        long_req = [
            BatchRerankItem("B1", "endurance", "blue_band", 480, 540, 1.0, 0.55, True),
            BatchRerankItem("B2", "sprint", "sprinter_lane", 540, 600, 2.0, 0.72, True),
            BatchRerankItem("B3", "pursuit", "stayer_line", 660, 720, 4.0, 0.68, True),
            BatchRerankItem("B4", "endurance", "blue_band", 720, 780, 6.0, 0.91, True),
            BatchRerankItem("B5", "sprint", "sprinter_lane", 840, 900, 8.0, 0.99, True),
        ]
        single_short = self.svc.rerank_single("req-short", short_req, windows, 0.10, "cfg-inv")
        single_long = self.svc.rerank_single("req-long", long_req, windows, 0.10, "cfg-inv")
        # Clear cache to ensure batch computes freshly rather than hitting single cache
        self.svc.invalidate_cache("cfg-inv-2")
        single_short = self.svc.rerank_single("req-short", short_req, windows, 0.10, "cfg-inv-2")
        single_long = self.svc.rerank_single("req-long", long_req, windows, 0.10, "cfg-inv-2")
        self.svc.invalidate_cache("cfg-inv-3")

        batch_out = self.svc.rerank_batch(
            [("req-short", short_req), ("req-long", long_req)],
            windows,
            0.10,
            "cfg-inv-3",
        )
        self.assertEqual([s.slot_id for s in single_short.kept_slots], [s.slot_id for s in batch_out[0].kept_slots])
        self.assertEqual([s.slot_id for s in single_long.kept_slots], [s.slot_id for s in batch_out[1].kept_slots])
        for s_item, b_item in zip(single_short.kept_slots, batch_out[0].kept_slots):
            self.assertLess(abs(s_item.final_score - b_item.final_score), 1e-6)
        for s_item, b_item in zip(single_long.kept_slots, batch_out[1].kept_slots):
            self.assertLess(abs(s_item.final_score - b_item.final_score), 1e-6)

    def test_proximity_decay_favors_nearer_session_at_equal_base_score(self) -> None:
        items = [
            BatchRerankItem("FAR", "sprint", "sprinter_lane", 720, 780, 8.0, 0.80, True),
            BatchRerankItem("NEAR", "sprint", "sprinter_lane", 480, 540, 0.5, 0.80, True),
        ]
        res = self.svc.rerank_single("req-decay", items, [], decay_lambda=0.12, config_hash="cfg-1")
        self.assertEqual([s.slot_id for s in res.kept_slots], ["NEAR", "FAR"])

    def test_inverted_maint_window_raises_error(self) -> None:
        with self.assertRaises(MaintFilterError) as ctx:
            MaintWindow("MW-BAD", start_min=660, end_min=600)
        self.assertEqual(ctx.exception.code, "INVALID_MAINT_WINDOW")

    def test_config_hash_cache_invalidation_clears_entries(self) -> None:
        items = [BatchRerankItem("S1", "sprint", "blue_band", 480, 540, 1.0, 0.75, True)]
        first = self.svc.rerank_single("req-c", items, [], 0.08, "hash-1")
        self.assertFalse(first.cache_hit)
        second = self.svc.rerank_single("req-c", items, [], 0.08, "hash-1")
        self.assertTrue(second.cache_hit)
        cleared = self.svc.invalidate_cache("hash-2")
        self.assertEqual(cleared, 1)
        third = self.svc.rerank_single("req-c", items, [], 0.08, "hash-2")
        self.assertFalse(third.cache_hit)


if __name__ == "__main__":
    unittest.main()
