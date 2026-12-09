"""Unit tests for bank_safety_ranker module."""

import math
import unittest
from decimal import Decimal, getcontext

from velodrome_track_rank.bank_safety_ranker import (
    BankRankingError,
    BankSafetyRankerService,
    RankPolicyWeights,
    TrackSlotCandidate,
    compute_expected_calibration_error,
    helmholtz_free_energy,
    stable_log_sum_exp,
    temperature_scaled_softmax,
)
from velodrome_track_rank.pace_welford_norm import TrackWelfordNormalizer
from velodrome_track_rank.rider_ctx_prep import RiderContextPrepService


class TestBankSafetyRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.prep = RiderContextPrepService()
        self.norm = TrackWelfordNormalizer()
        self.ranker = BankSafetyRankerService()
        self.weights = RankPolicyWeights()
        self.rider = self.prep.parse_raw_payload(
            {
                "rider_id": "R-RANK-01",
                "bike_type": "sprint_carbon",
                "max_bank_deg": 45.0,
                "target_pace_group": "sprint",
                "preferred_window": "08:00-12:00",
                "fitness_tier": "elite",
            }
        )
        self.candidates = [
            TrackSlotCandidate("S1", "sprint", "sprinter_lane", 480, 540, 44.0, 46.0, 0.64, 65.0, 0.12, 1.19, 1.0, 0.5),
            TrackSlotCandidate("S2", "pursuit", "stayer_line", 540, 600, 42.0, 47.0, 0.61, 57.0, 0.16, 1.19, 2.0, 0.2),
            TrackSlotCandidate("S3", "endurance", "blue_band", 600, 660, 38.0, 48.0, 0.59, 49.0, 0.19, 1.20, 3.0, 0.1),
        ]
        self.norm.fit([
            {
                "slot_id": c.slot_id,
                "track_humidity_pct": c.track_humidity_pct,
                "bank_friction_mu": c.bank_friction_mu,
                "lane_speed_kph": c.lane_speed_kph,
                "plank_wear_idx": c.plank_wear_idx,
                "air_density_kgm3": c.air_density_kgm3,
            }
            for c in self.candidates
        ])
        self.norm_map = {
            c.slot_id: self.norm.transform_single(
                {
                    "slot_id": c.slot_id,
                    "track_humidity_pct": c.track_humidity_pct,
                    "bank_friction_mu": c.bank_friction_mu,
                    "lane_speed_kph": c.lane_speed_kph,
                    "plank_wear_idx": c.plank_wear_idx,
                    "air_density_kgm3": c.air_density_kgm3,
                }
            )
            for c in self.candidates
        }

    def test_extreme_500_logits_stability_and_decimal_parity(self) -> None:
        logits = [500.0, 499.2, -500.0]
        lse = stable_log_sum_exp(logits)
        probs = temperature_scaled_softmax(logits, temperature=1.0)
        self.assertTrue(math.isfinite(lse))
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)

        getcontext().prec = 60
        dec_sum = sum(Decimal(str(x)).exp() for x in logits)
        dec_lse = float(dec_sum.ln())
        self.assertLess(abs(lse - dec_lse), 1e-6)
        dec_probs = [float(Decimal(str(x)).exp() / dec_sum) for x in logits]
        for p, dp in zip(probs, dec_probs):
            self.assertLess(abs(p - dp), 1e-6)

    def test_negative_500_logits_do_not_underflow_to_nan(self) -> None:
        logits = [-500.0, -501.0, -505.0]
        probs = temperature_scaled_softmax(logits, temperature=1.2)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertGreater(probs[0], probs[1])

    def test_temperature_scaling_reduces_calibration_ece(self) -> None:
        raw_logits = [3.5, 2.9, 2.6, 2.2, 1.8, 0.2, -0.4, -1.2]
        labels = [1, 0, 1, 0, 1, 0, 0, 0]
        uncalibrated_conf = [max(temperature_scaled_softmax([z, 0.0], temperature=0.35)) for z in raw_logits]
        calibrated_conf = [max(temperature_scaled_softmax([z, 0.0], temperature=2.2)) for z in raw_logits]
        ece_raw = compute_expected_calibration_error(uncalibrated_conf, labels, n_bins=5)
        ece_cal = compute_expected_calibration_error(calibrated_conf, labels, n_bins=5)
        self.assertLess(ece_cal, ece_raw)

    def test_high_free_energy_and_impossible_air_density_trigger_ood(self) -> None:
        ood_cand = TrackSlotCandidate(
            "OOD-1", "sprint", "sprinter_lane", 480, 540, 44.0, 46.0, 0.64, 65.0, 0.12, 0.10, 1.0, -10.0
        )
        norm_ood = self.norm.transform_single(
            {
                "slot_id": "OOD-1",
                "track_humidity_pct": 46.0,
                "bank_friction_mu": 0.64,
                "lane_speed_kph": 65.0,
                "plank_wear_idx": 0.12,
                "air_density_kgm3": 0.10,
            }
        )
        res = self.ranker.score_and_rank(
            self.rider,
            [ood_cand],
            {"OOD-1": norm_ood},
            self.weights,
            config_hash="cfg-v1",
        )
        self.assertTrue(res.ood_rejected)
        self.assertTrue(any("IMPOSSIBLE_AIR_DENSITY" in reason for reason in res.ood_reasons))
        self.assertFalse(res.ranked_slots[0].safety_eligible)

    def test_config_hash_bound_cache_hits_and_invalidates(self) -> None:
        first = self.ranker.score_and_rank(self.rider, self.candidates, self.norm_map, self.weights, "hash-a")
        self.assertFalse(first.cache_hit)
        second = self.ranker.score_and_rank(self.rider, self.candidates, self.norm_map, self.weights, "hash-a")
        self.assertTrue(second.cache_hit)
        self.ranker.invalidate_cache("hash-b")
        third = self.ranker.score_and_rank(self.rider, self.candidates, self.norm_map, self.weights, "hash-b")
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "hash-b")

    def test_bank_tolerance_and_grip_blocks_unsafe_slots(self) -> None:
        steep = TrackSlotCandidate("STEEP", "sprint", "sprinter_lane", 480, 540, 49.0, 46.0, 0.35, 65.0, 0.12, 1.19, 1.0, 0.5)
        res = self.ranker.score_and_rank(
            self.rider,
            self.candidates + [steep],
            {**self.norm_map, "STEEP": self.norm_map["S1"]},
            self.weights,
            "hash-safe",
        )
        self.assertEqual(len(res.blocked_slots), 1)
        self.assertEqual(res.blocked_slots[0].slot_id, "STEEP")
        self.assertIn("EXCEEDS_RIDER_BANK_TOLERANCE", res.blocked_slots[0].rejection_reasons)
        self.assertIn("LOW_PINE_RUBBER_GRIP", res.blocked_slots[0].rejection_reasons)
        self.assertGreater(helmholtz_free_energy([-5.0, -6.0], 1.0), 4.0)


if __name__ == "__main__":
    unittest.main()
