"""Unit tests for track_policy_vault module."""

import tempfile
import unittest
from pathlib import Path

from velodrome_track_rank.bank_safety_ranker import (
    BankSafetyRankerService,
    RankPolicyWeights,
    TrackSlotCandidate,
)
from velodrome_track_rank.pace_welford_norm import TrackWelfordNormalizer
from velodrome_track_rank.plank_maint_rerank import BatchRerankItem, PlankMaintRerankService
from velodrome_track_rank.rider_ctx_prep import RiderContextPrepService
from velodrome_track_rank.track_policy_vault import (
    PolicyValidationError,
    TrackPolicyVaultService,
)
from velodrome_track_rank.velodrome_journal import VelodromeJournalService
from velodrome_track_rank.velodrome_wal_db import StalePolicyCommitError, VelodromeWalDb


def _base_policy() -> dict:
    return {
        "schema_version": 1,
        "temperature": 1.35,
        "max_free_energy": -0.25,
        "welford_eps": 1e-8,
        "pace_quotas": {"sprint": 0.4, "pursuit": 0.35, "endurance": 0.25},
        "sliding_window_size": 3,
        "max_consecutive_same_group": 1,
        "proximity_decay_lambda": 0.08,
        "maint_buffer_minutes": 0,
        "min_rubber_grip_mu": 0.42,
    }


class TestTrackPolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="velo_vault_")
        self.db = VelodromeWalDb(Path(self.tmpdir.name) / "vault.sqlite3")
        self.ranker = BankSafetyRankerService()
        self.reranker = PlankMaintRerankService()
        self.journal = VelodromeJournalService(self.db)
        self.vault = TrackPolicyVaultService(
            db=self.db,
            ranker_service=self.ranker,
            rerank_service=self.reranker,
            journal_service=self.journal,
        )
        self.vault.ensure_bootstrapped(_base_policy())

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_bootstrap_creates_version_one_in_wal_mode(self) -> None:
        snap = self.vault.get_active_policy()
        self.assertEqual(snap.version, 1)
        self.assertEqual(snap.source_action, "bootstrap")
        conn = self.db.read_only()
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(str(mode).lower(), "wal")

    def test_publish_increments_version_and_rotates_config_hash(self) -> None:
        v1 = self.vault.get_active_policy()
        updated = _base_policy()
        updated["temperature"] = 1.65
        summary = self.vault.publish_policy(updated, expected_version=1, author="ops", reason="tune_temp")
        self.assertEqual(summary.previous_version, 1)
        self.assertEqual(summary.active_version, 2)
        self.assertNotEqual(summary.previous_config_hash, summary.active_config_hash)

    def test_stale_expected_version_rejected_without_mutating_state(self) -> None:
        p2 = _base_policy()
        p2["temperature"] = 1.5
        self.vault.publish_policy(p2, expected_version=1, author="ops1", reason="v2")

        p_stale = _base_policy()
        p_stale["temperature"] = 2.0
        with self.assertRaises(StalePolicyCommitError) as ctx:
            self.vault.publish_policy(p_stale, expected_version=1, author="ops2", reason="stale_overwrite")
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)
        active = self.vault.get_active_policy()
        self.assertEqual(active.version, 2)
        self.assertAlmostEqual(active.policy["temperature"], 1.5)

    def test_publish_broadcasts_config_hash_invalidation_to_three_downstream_caches(self) -> None:
        v1 = self.vault.get_active_policy()
        rider = RiderContextPrepService().parse_raw_payload(
            {
                "rider_id": "R-CACHE",
                "bike_type": "track_fixed",
                "max_bank_deg": 45.0,
                "target_pace_group": "sprint",
                "preferred_window": "08:00-12:00",
            }
        )
        cand = TrackSlotCandidate("S1", "sprint", "sprinter_lane", 480, 540, 44.0, 46.0, 0.64, 65.0, 0.12, 1.19, 1.0, 0.5)
        norm = TrackWelfordNormalizer()
        norm.fit(
            [
                {
                    "slot_id": "S1",
                    "track_humidity_pct": 46.0,
                    "bank_friction_mu": 0.64,
                    "lane_speed_kph": 65.0,
                    "plank_wear_idx": 0.12,
                    "air_density_kgm3": 1.19,
                }
            ]
        )
        norm_map = {"S1": norm.transform_single({
            "slot_id": "S1",
            "track_humidity_pct": 46.0,
            "bank_friction_mu": 0.64,
            "lane_speed_kph": 65.0,
            "plank_wear_idx": 0.12,
            "air_density_kgm3": 1.19,
        })}
        self.ranker.score_and_rank(rider, [cand], norm_map, RankPolicyWeights(), v1.config_hash)
        self.reranker.rerank_single(
            "req-1",
            [BatchRerankItem("S1", "sprint", "sprinter_lane", 480, 540, 1.0, 0.8, True)],
            [],
            0.08,
            v1.config_hash,
        )
        self.journal.append_decision("req-1", v1.config_hash, {"kept": ["S1"]})
        self.journal.verify_chain(v1.config_hash)

        self.assertEqual(self.ranker.cache.size(), 1)
        self.assertEqual(self.reranker.cache.size(), 1)

        p2 = _base_policy()
        p2["maint_buffer_minutes"] = 5
        summary = self.vault.publish_policy(p2, expected_version=1, author="ops", reason="buffer_change")

        self.assertEqual(summary.invalidated_targets["bank_safety_ranker"], 1)
        self.assertEqual(summary.invalidated_targets["plank_maint_rerank"], 1)
        self.assertEqual(summary.invalidated_targets["velodrome_journal"], 1)
        self.assertEqual(self.ranker.cache.size(), 0)
        self.assertEqual(self.reranker.cache.size(), 0)
        self.assertEqual(self.ranker.cache.active_config_hash, summary.active_config_hash)
        self.assertEqual(self.reranker.cache.active_config_hash, summary.active_config_hash)
        self.assertEqual(self.journal.cache.active_config_hash, summary.active_config_hash)

    def test_rollback_creates_monotonic_version_and_restores_hash(self) -> None:
        v1 = self.vault.get_active_policy()
        p2 = _base_policy()
        p2["temperature"] = 1.9
        self.vault.publish_policy(p2, expected_version=1, author="ops", reason="v2")
        rb = self.vault.rollback_policy(target_version=1, expected_version=2, author="ops", reason="revert")
        self.assertEqual(rb.active_version, 3)
        self.assertEqual(rb.active_config_hash, v1.config_hash)
        self.assertEqual(self.vault.get_active_policy().parent_version, 1)

    def test_invalid_policy_rejected_without_version_advance(self) -> None:
        bad = _base_policy()
        bad["temperature"] = -1.0
        with self.assertRaises(PolicyValidationError) as ctx:
            self.vault.publish_policy(bad, expected_version=1, author="ops", reason="bad")
        self.assertEqual(ctx.exception.code, "INVALID_TEMPERATURE")
        self.assertEqual(self.vault.get_active_policy().version, 1)


if __name__ == "__main__":
    unittest.main()
