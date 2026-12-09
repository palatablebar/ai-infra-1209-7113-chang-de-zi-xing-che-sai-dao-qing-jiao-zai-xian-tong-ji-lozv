"""Unit tests for pace_welford_norm module."""

import math
import unittest

from velodrome_track_rank.pace_welford_norm import (
    TelemetrySample,
    TelemetryValidationError,
    TrackWelfordNormalizer,
    WelfordAccumulator,
    merge_welford_accumulators,
)


class TestPaceWelfordNorm(unittest.TestCase):
    def test_large_constant_offset_prevents_catastrophic_cancellation(self) -> None:
        acc = WelfordAccumulator("track_humidity_pct", eps=1e-12)
        offsets = [0.001, 0.002, 0.003, 0.004, 0.005]
        for off in offsets:
            acc.update(1e6 + off)
        var = acc.variance(ddof=0)
        std = acc.std_dev(ddof=0)
        self.assertGreater(var, 0.0)
        self.assertTrue(math.isfinite(std))
        # Exact population variance of [1,2,3,4,5] * 1e-3 is 2e-6
        self.assertAlmostEqual(var, 2e-6, places=10)
        z = acc.standardize(1e6 + 0.005)
        self.assertTrue(math.isfinite(z))
        self.assertAlmostEqual(z, 0.002 / math.sqrt(2e-6 + 1e-12), places=5)

    def test_zero_variance_constant_feature_avoids_div_zero(self) -> None:
        acc = WelfordAccumulator("bank_friction_mu", eps=1e-8)
        for _ in range(10):
            acc.update(0.62)
        snap = acc.snapshot()
        self.assertTrue(snap.is_constant)
        self.assertEqual(snap.variance, 0.0)
        self.assertGreater(snap.std_dev, 0.0)
        self.assertEqual(acc.standardize(0.62), 0.0)

    def test_chans_parallel_merge_matches_single_pass_welford(self) -> None:
        values = [44.1, 46.8, 49.2, 45.0, 51.3, 47.7, 43.9, 50.4]
        full = WelfordAccumulator("track_humidity_pct")
        left = WelfordAccumulator("track_humidity_pct")
        right = WelfordAccumulator("track_humidity_pct")
        for idx, val in enumerate(values):
            full.update(val)
            if idx < 3:
                left.update(val)
            else:
                right.update(val)
        merged = merge_welford_accumulators(left, right)
        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=11)
        self.assertAlmostEqual(merged.variance(), full.variance(), places=11)

    def test_single_vs_batch_transform_identical(self) -> None:
        norm = TrackWelfordNormalizer(eps=1e-8)
        refs = [
            TelemetrySample("R1", 45.0, 0.61, 52.0, 0.14, 1.19),
            TelemetrySample("R2", 48.0, 0.59, 58.0, 0.18, 1.18),
            TelemetrySample("R3", 50.0, 0.56, 62.0, 0.22, 1.17),
        ]
        norm.fit(refs)
        batch_out = norm.transform_batch(refs)
        for sample, b_res in zip(refs, batch_out):
            s_res = norm.transform_single(sample)
            self.assertEqual(s_res.z_scores, b_res.z_scores)

    def test_non_finite_telemetry_raises_validation_error(self) -> None:
        norm = TrackWelfordNormalizer()
        with self.assertRaises(TelemetryValidationError) as ctx:
            norm.fit([TelemetrySample("BAD", float("inf"), 0.6, 55.0, 0.1, 1.2)])
        self.assertEqual(ctx.exception.code, "NON_FINITE_TELEMETRY")

    def test_missing_telemetry_field_rejected(self) -> None:
        norm = TrackWelfordNormalizer()
        with self.assertRaises(TelemetryValidationError) as ctx:
            norm.fit([{"slot_id": "S1", "track_humidity_pct": 46.0}])
        self.assertEqual(ctx.exception.code, "MISSING_TELEMETRY_FIELDS")


if __name__ == "__main__":
    unittest.main()
