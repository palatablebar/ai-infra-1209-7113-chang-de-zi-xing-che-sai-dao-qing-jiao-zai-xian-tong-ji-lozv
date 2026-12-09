"""Unit tests for rider_ctx_prep module."""

import unittest

from velodrome_track_rank.rider_ctx_prep import (
    RiderContextPrepService,
    RiderPrepValidationError,
)


class TestRiderCtxPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = RiderContextPrepService()

    def test_valid_hhmm_window_and_alias_normalization(self) -> None:
        profile = self.svc.parse_raw_payload(
            {
                "rider_id": "R-01",
                "bike_type": "fixed_gear",
                "max_bank_deg": 44.5,
                "target_pace_group": "flying_200",
                "preferred_window": "08:30-11:45",
                "fitness_tier": "elite",
                "tire_width_mm": 22.5,
                "tire_pressure_psi": 160.0,
                "top_k": 6,
            }
        )
        self.assertEqual(profile.bike_type, "track_fixed")
        self.assertEqual(profile.target_pace_group, "sprint")
        self.assertEqual(profile.preferred_start_min, 510)
        self.assertEqual(profile.preferred_end_min, 705)
        self.assertEqual(profile.preferred_duration_min, 195)
        self.assertEqual(profile.fitness_factor, 1.0)

    def test_prohibited_road_freewheel_bike_rejected(self) -> None:
        with self.assertRaises(RiderPrepValidationError) as ctx:
            self.svc.parse_raw_payload(
                {
                    "rider_id": "R-02",
                    "bike_type": "road_freewheel",
                    "max_bank_deg": 40.0,
                    "target_pace_group": "endurance",
                    "preferred_window": "09:00-10:00",
                }
            )
        self.assertEqual(ctx.exception.code, "UNSAFE_BIKE_TYPE")

    def test_inverted_or_empty_window_rejected(self) -> None:
        with self.assertRaises(RiderPrepValidationError) as ctx:
            self.svc.parse_raw_payload(
                {
                    "rider_id": "R-03",
                    "bike_type": "track_fixed",
                    "max_bank_deg": 42.0,
                    "target_pace_group": "pursuit",
                    "preferred_start_min": 600,
                    "preferred_end_min": 600,
                }
            )
        self.assertEqual(ctx.exception.code, "INVALID_HALF_OPEN_WINDOW")

    def test_non_finite_bank_angle_rejected(self) -> None:
        with self.assertRaises(RiderPrepValidationError) as ctx:
            self.svc.parse_raw_payload(
                {
                    "rider_id": "R-04",
                    "bike_type": "track_fixed",
                    "max_bank_deg": float("nan"),
                    "target_pace_group": "sprint",
                    "preferred_window": "10:00-12:00",
                }
            )
        self.assertEqual(ctx.exception.code, "NON_FINITE_NUMBER")

    def test_tire_width_and_pressure_guards(self) -> None:
        with self.assertRaises(RiderPrepValidationError) as ctx:
            self.svc.parse_raw_payload(
                {
                    "rider_id": "R-05",
                    "bike_type": "sprint_carbon",
                    "max_bank_deg": 44.0,
                    "target_pace_group": "sprint",
                    "preferred_window": "10:00-12:00",
                    "tire_width_mm": 35.0,
                }
            )
        self.assertEqual(ctx.exception.code, "UNSAFE_TIRE_WIDTH")

    def test_batch_isolation_quarantines_dirty_rows(self) -> None:
        batch = self.svc.prepare_batch(
            [
                {
                    "rider_id": "OK-1",
                    "bike_type": "keirin_steel",
                    "max_bank_deg": 45.0,
                    "target_pace_group": "keirin",
                    "preferred_window": {"start_min": 480, "end_min": 600},
                },
                {
                    "rider_id": "BAD-1",
                    "bike_type": "gravel",
                    "max_bank_deg": 35.0,
                    "target_pace_group": "endurance",
                    "preferred_window": "08:00-09:00",
                },
                {
                    "rider_id": "BAD-2",
                    "bike_type": "track_fixed",
                    "max_bank_deg": 80.0,
                    "target_pace_group": "sprint",
                    "preferred_window": "08:00-09:00",
                },
            ]
        )
        self.assertEqual(len(batch.accepted), 1)
        self.assertEqual(len(batch.rejected), 2)
        self.assertEqual(batch.rejected[0].code, "UNSAFE_BIKE_TYPE")
        self.assertEqual(batch.rejected[1].code, "BANK_TOLERANCE_OUT_OF_RANGE")


if __name__ == "__main__":
    unittest.main()
