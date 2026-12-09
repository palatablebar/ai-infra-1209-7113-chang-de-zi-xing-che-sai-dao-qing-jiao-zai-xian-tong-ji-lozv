"""Unit tests for cadence_div_mixer module."""

import unittest

from velodrome_track_rank.bank_safety_ranker import RankedTrackSlot
from velodrome_track_rank.cadence_div_mixer import (
    CadenceDiversityMixerService,
    CadenceMixError,
    hamilton_largest_remainder_quotas,
)


def _make_slot(slot_id: str, group: str, prob: float, start_min: int = 480) -> RankedTrackSlot:
    return RankedTrackSlot(
        slot_id=slot_id,
        pace_group=group,
        zone="blue_band",
        start_min=start_min,
        end_min=start_min + 60,
        bank_angle_deg=42.0,
        lead_hours=1.0,
        raw_logit=prob * 3.0,
        calibrated_prob=prob,
        safety_eligible=True,
    )


class TestCadenceDivMixer(unittest.TestCase):
    def setUp(self) -> None:
        self.mixer = CadenceDiversityMixerService()

    def test_hamilton_largest_remainder_conserves_exact_total(self) -> None:
        proportions = {"sprint": 0.4, "pursuit": 0.35, "endurance": 0.25}
        for total in (1, 2, 3, 5, 7, 10, 11, 17):
            quotas = hamilton_largest_remainder_quotas(proportions, total)
            self.assertEqual(sum(quotas.values()), total)
        q7 = hamilton_largest_remainder_quotas(proportions, 7)
        # 7*0.4=2.8, 7*0.35=2.45, 7*0.25=1.75 -> floors 2,2,1 (sum 5), rem 0.8, 0.75, 0.45 -> sprint+1, endurance+1
        self.assertEqual(q7, {"sprint": 3, "pursuit": 2, "endurance": 2})

    def test_sliding_window_prevents_consecutive_same_group_domination(self) -> None:
        slots = [
            _make_slot("SP-1", "sprint", 0.30),
            _make_slot("SP-2", "sprint", 0.28),
            _make_slot("SP-3", "sprint", 0.26),
            _make_slot("PR-1", "pursuit", 0.10),
            _make_slot("PR-2", "pursuit", 0.08),
            _make_slot("EN-1", "endurance", 0.05),
            _make_slot("EN-2", "endurance", 0.04),
        ]
        plan = self.mixer.mix(
            ranked_slots=slots,
            pace_quotas={"sprint": 0.4, "pursuit": 0.35, "endurance": 0.25},
            top_k=6,
            sliding_window_size=3,
            max_consecutive_same_group=1,
        )
        self.assertTrue(plan.quota_sum_conserved)
        self.assertEqual(plan.effective_k, 6)
        self.assertEqual(plan.max_consecutive_run, 1)
        self.assertEqual(sum(plan.realized_counts.values()), 6)

    def test_supply_shortfall_reallocates_to_conserve_total_slots(self) -> None:
        slots = [
            _make_slot("SP-1", "sprint", 0.40),
            _make_slot("SP-2", "sprint", 0.30),
            _make_slot("SP-3", "sprint", 0.20),
            _make_slot("PR-1", "pursuit", 0.05),
            _make_slot("EN-1", "endurance", 0.05),
        ]
        plan = self.mixer.mix(
            ranked_slots=slots,
            pace_quotas={"sprint": 0.2, "pursuit": 0.4, "endurance": 0.4},
            top_k=5,
            sliding_window_size=2,
            max_consecutive_same_group=1,
        )
        self.assertTrue(plan.quota_sum_conserved)
        self.assertEqual(plan.effective_k, 5)
        self.assertEqual(sum(plan.realized_counts.values()), 5)
        self.assertTrue(any("SUPPLY_SHORTFALL" in note for note in plan.shortfall_notes))

    def test_ineligible_slots_excluded_before_quota_mixing(self) -> None:
        blocked = RankedTrackSlot("BLK", "sprint", "blue_band", 480, 540, 45.0, 1.0, 9.0, 0.99, False)
        ok_list = [_make_slot("PR-1", "pursuit", 0.5), _make_slot("EN-1", "endurance", 0.5)]
        plan = self.mixer.mix([blocked] + ok_list, {"sprint": 0.3, "pursuit": 0.35, "endurance": 0.35}, top_k=3)
        self.assertEqual(plan.effective_k, 2)
        self.assertNotIn("BLK", [item.slot_id for item in plan.items])

    def test_invalid_quota_configuration_raises_error(self) -> None:
        with self.assertRaises(CadenceMixError) as ctx:
            hamilton_largest_remainder_quotas({"sprint": 0.0, "pursuit": 0.0}, 5)
        self.assertEqual(ctx.exception.code, "ZERO_QUOTA_SUM")

    def test_empty_eligible_returns_zero_conserved_plan(self) -> None:
        plan = self.mixer.mix([], {"sprint": 0.5, "pursuit": 0.5}, top_k=4)
        self.assertEqual(plan.effective_k, 0)
        self.assertTrue(plan.quota_sum_conserved)
        self.assertIn("NO_ELIGIBLE_CANDIDATES", plan.shortfall_notes)


if __name__ == "__main__":
    unittest.main()
