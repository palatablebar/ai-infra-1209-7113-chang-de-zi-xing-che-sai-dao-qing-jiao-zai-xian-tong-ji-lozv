"""Tests for the evening-peak reservation coalescing subsystem.

Covers the task contract:
* shuffled / out-of-order / empty-padded candidate chunks produce exactly the full-run
  safety scores, pace dispersal order, and final schedule;
* mixed long/short orders are packed by a deterministic fairness planner with bounded
  short-order wait and every decision is journaled;
* coalesced batch output is element-wise equivalent to per-order pipeline runs;
* concurrent policy publish / rollback makes later schedules exclude the current version's
  maintenance windows;
* streaming execution keeps peak memory within the 2x per-order bound;
* HTTP and CLI entry points expose the batch workflow.
"""

from __future__ import annotations

import io
import json
import contextlib
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from velodrome_track_rank.bank_safety_ranker import (
    BankRankingError,
    BankSafetyRankerService,
    RankPolicyWeights,
    TrackSlotCandidate,
)
from velodrome_track_rank.cli import main as cli_main
from velodrome_track_rank.pace_welford_norm import TelemetrySample, TrackWelfordNormalizer
from velodrome_track_rank.rank_orchestrator import VelodromeRankOrchestrator
from velodrome_track_rank.reservation_batch import (
    BatchPlannerConfig,
    ReservationBatchCoordinator,
    ReservationBatchPlanner,
    ReservationOrder,
    build_peak_batch_request,
    compare_chunk_variants,
    generate_peak_orders,
    resolve_maint_windows,
)
from velodrome_track_rank.reservation_batch.scoring import build_shuffled_padded_chunks
from velodrome_track_rank.server import create_server
from velodrome_track_rank.velodrome_wal_db import StalePolicyCommitError

ROOT = Path(__file__).resolve().parents[1]


def _candidate(slot_id: str, start: int, end: int, **overrides) -> TrackSlotCandidate:
    params = dict(
        slot_id=slot_id,
        pace_group="sprint",
        zone="sprinter_lane",
        start_min=start,
        end_min=end,
        bank_angle_deg=44.0,
        track_humidity_pct=47.0,
        bank_friction_mu=0.62,
        lane_speed_kph=58.0,
        plank_wear_idx=0.16,
        air_density_kgm3=1.19,
        lead_hours=1.0,
        base_logit_bias=0.2,
    )
    params.update(overrides)
    return TrackSlotCandidate(**params)


def _rider(**overrides):
    from velodrome_track_rank.rider_ctx_prep import RiderContextPrepService

    raw = {
        "rider_id": "R-TEST",
        "bike_type": "track_fixed",
        "max_bank_deg": 48.0,
        "target_pace_group": "sprint",
        "preferred_start_min": 600,
        "preferred_end_min": 1200,
        "fitness_tier": "elite",
        "tire_width_mm": 23.0,
        "tire_pressure_psi": 140.0,
        "top_k": 8,
    }
    raw.update(overrides)
    return RiderContextPrepService().parse_raw_payload(raw)


def _fit_normalizer(candidates):
    norm = TrackWelfordNormalizer(eps=1e-8)
    norm.fit(
        [
            TelemetrySample(
                slot_id=c.slot_id,
                track_humidity_pct=c.track_humidity_pct,
                bank_friction_mu=c.bank_friction_mu,
                lane_speed_kph=c.lane_speed_kph,
                plank_wear_idx=c.plank_wear_idx,
                air_density_kgm3=c.air_density_kgm3,
            )
            for c in candidates
        ]
    )
    return norm


def _norm_map(norm, candidates):
    return {
        c.slot_id: norm.transform_single(
            TelemetrySample(
                slot_id=c.slot_id,
                track_humidity_pct=c.track_humidity_pct,
                bank_friction_mu=c.bank_friction_mu,
                lane_speed_kph=c.lane_speed_kph,
                plank_wear_idx=c.plank_wear_idx,
                air_density_kgm3=c.air_density_kgm3,
            )
        )
        for c in candidates
    }


class TestChunkedSafetyInvariance(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = [
            _candidate("S1", 480, 540, base_logit_bias=0.9),
            _candidate("S2", 540, 600, pace_group="pursuit", zone="stayer_line", base_logit_bias=0.2),
            _candidate("S3", 600, 660, pace_group="endurance", zone="blue_band", base_logit_bias=-0.4),
            _candidate("S4", 660, 720, base_logit_bias=0.55, bank_angle_deg=46.0),
            _candidate("S5", 720, 780, pace_group="pursuit", zone="stayer_line", base_logit_bias=0.1),
            _candidate("S6", 780, 840, pace_group="endurance", zone="blue_band", base_logit_bias=0.7),
        ]
        self.rider = _rider()
        self.norm = _fit_normalizer(self.candidates)
        self.norm_map = _norm_map(self.norm, self.candidates)
        self.weights = RankPolicyWeights()
        self.config_hash = "cfg-chunk-test"

    def _full(self):
        return BankSafetyRankerService().score_and_rank(
            self.rider, self.candidates, self.norm_map, self.weights, self.config_hash
        )

    def test_chunk_sizes_shuffled_and_padded_match_full_exactly(self) -> None:
        full = self._full()
        baseline_ids = [s.slot_id for s in full.ranked_slots]
        baseline_probs = {s.slot_id: s.calibrated_prob for s in full.ranked_slots}
        baseline_blocked = [s.slot_id for s in full.blocked_slots]

        for chunk_size in (1, 2, 3, 5, 6):
            for seed in (1, 7, 42):
                chunks = build_shuffled_padded_chunks(self.candidates, chunk_size, seed)
                variant = BankSafetyRankerService().score_and_rank_chunked(
                    self.rider,
                    self.candidates,
                    self.norm_map,
                    self.weights,
                    self.config_hash,
                    chunks=chunks,
                )
                self.assertEqual(
                    [s.slot_id for s in variant.ranked_slots],
                    baseline_ids,
                    msg=f"rank order diverged chunk_size={chunk_size} seed={seed}",
                )
                self.assertEqual([s.slot_id for s in variant.blocked_slots], baseline_blocked)
                for slot in variant.ranked_slots:
                    self.assertLess(
                        abs(slot.calibrated_prob - baseline_probs[slot.slot_id]),
                        1e-12,
                    )
                    self.assertEqual(slot.raw_logit, full.ranked_slots[
                        next(i for i, s in enumerate(full.ranked_slots) if s.slot_id == slot.slot_id)
                    ].raw_logit)
                self.assertEqual(variant.ood_rejected, full.ood_rejected)

    def test_chunk_order_permutation_and_pad_flag(self) -> None:
        full = self._full()
        baseline = [s.slot_id for s in full.ranked_slots]
        # Split into three contiguous chunks, then consume them in a reversed permutation.
        chunks = [self.candidates[0:2], self.candidates[2:4], self.candidates[4:6]]
        variant = BankSafetyRankerService().score_and_rank_chunked(
            self.rider,
            self.candidates,
            self.norm_map,
            self.weights,
            self.config_hash,
            chunks=chunks,
            chunk_order=(2, 0, 1),
            pad_empty=True,
        )
        self.assertEqual([s.slot_id for s in variant.ranked_slots], baseline)

        # chunk_size + seed path also shuffles chunk order internally.
        variant2 = BankSafetyRankerService().score_and_rank_chunked(
            self.rider,
            self.candidates,
            self.norm_map,
            self.weights,
            self.config_hash,
            chunk_size=2,
            chunk_seed=99,
            pad_empty=True,
        )
        self.assertEqual([s.slot_id for s in variant2.ranked_slots], baseline)

    def test_empty_chunks_and_none_padding_are_masked(self) -> None:
        full = self._full()
        chunks = [
            [],
            [self.candidates[0], None, self.candidates[1]],
            [None],
            [self.candidates[2], self.candidates[3]],
            [],
            [self.candidates[4], self.candidates[5], {"slot_id": "__PAD__", "valid_mask": False}],
        ]
        variant = BankSafetyRankerService().score_and_rank_chunked(
            self.rider,
            self.candidates,
            self.norm_map,
            self.weights,
            self.config_hash,
            chunks=chunks,
        )
        self.assertEqual(
            [s.slot_id for s in variant.ranked_slots],
            [s.slot_id for s in full.ranked_slots],
        )

    def test_chunk_coverage_and_duplicate_errors(self) -> None:
        svc = BankSafetyRankerService()
        with self.assertRaises(BankRankingError) as ctx:
            svc.score_and_rank_chunked(
                self.rider,
                self.candidates,
                self.norm_map,
                self.weights,
                self.config_hash,
                chunks=[self.candidates[:3]],  # omits S4..S6
            )
        self.assertEqual(ctx.exception.code, "CHUNK_COVERAGE_MISMATCH")

        with self.assertRaises(BankRankingError) as ctx2:
            svc.score_and_rank_chunked(
                self.rider,
                self.candidates,
                self.norm_map,
                self.weights,
                self.config_hash,
                chunks=[self.candidates[:2], self.candidates[1:]],  # S2 duplicated
            )
        self.assertEqual(ctx2.exception.code, "CHUNK_DUPLICATE_SLOT")

        with self.assertRaises(BankRankingError) as ctx3:
            svc.score_and_rank_chunked(
                self.rider,
                self.candidates,
                self.norm_map,
                self.weights,
                self.config_hash,
                chunk_size=2,
                chunk_order=(0, 1, 9),
            )
        self.assertEqual(ctx3.exception.code, "INVALID_CHUNK_ORDER")

    def test_compare_chunk_variants_helper_reports_passed(self) -> None:
        report = compare_chunk_variants(
            self.rider,
            self.candidates,
            self.norm_map,
            self.weights,
            self.config_hash,
            chunk_sizes=(1, 2, 3),
            seeds=(3,),
        )
        self.assertTrue(report["passed"], msg=report)
        self.assertEqual(report["order_mismatches"], 0)
        self.assertLess(report["max_abs_prob_diff"], 1e-9)


class TestBatchPlanner(unittest.TestCase):
    def _order(self, order_id, seq, cost, *, group="sprint", duration=60, rider_id=None):
        raw = {
            "order_id": order_id,
            "enqueue_seq": seq,
            "group_key": group,
            "cost_units": cost,
            "duration_min": duration,
            "rider": {
                "rider_id": rider_id or f"R-{order_id}",
                "bike_type": "track_fixed",
                "max_bank_deg": 48.0,
                "target_pace_group": group if group in ("sprint", "pursuit", "endurance") else "sprint",
                "preferred_start_min": 600,
                "preferred_end_min": 600 + max(30, duration),
                "fitness_tier": "club",
                "tire_width_mm": 23.0,
                "tire_pressure_psi": 135.0,
            },
            "candidates": [{"slot_id": f"{order_id}-SLOT", "start_min": 700, "end_min": 760}],
        }
        return ReservationOrder.from_raw(raw, seq, rider=_rider(rider_id=f"R-{order_id}"))

    def test_partition_covers_every_order_exactly_once_and_is_deterministic(self) -> None:
        orders = [self._order(f"O{i}", i, float((i % 5) + 1)) for i in range(12)]
        cfg = BatchPlannerConfig(max_batch_orders=3, max_batch_cost_units=8.0)
        planner = ReservationBatchPlanner(cfg)
        plan_a = planner.plan(orders)
        plan_b = planner.plan(orders)
        self.assertEqual(plan_a.to_dict(), plan_b.to_dict())
        member_ids = [oid for b in plan_a.batches for oid in b.order_ids]
        self.assertEqual(sorted(member_ids), sorted(o.order_id for o in orders))
        self.assertEqual(len(member_ids), len(set(member_ids)))
        for batch in plan_a.batches:
            self.assertLessEqual(batch.member_count, cfg.max_batch_orders)
            self.assertLessEqual(batch.cost_units, cfg.max_batch_cost_units + 1e-9)
            self.assertTrue(batch.rationale)
            self.assertTrue(batch.reason_codes)

    def test_short_is_split_from_expensive_long_by_wait_budget(self) -> None:
        long_order = self._order("LONG", 0, 12.0, group="endurance", duration=240)
        short = self._order("SHORT", 1, 2.0, duration=45)
        cfg = BatchPlannerConfig(
            max_batch_orders=10,
            max_batch_cost_units=100.0,
            max_short_response_wait_cost=6.0,
            cross_group_coalesce=True,
        )
        plan = ReservationBatchPlanner(cfg).plan([short, long_order])
        self.assertEqual(len(plan.batches), 2)
        short_batch = next(b for b in plan.batches if "SHORT" in b.order_ids)
        self.assertEqual(short_batch.order_ids, ("SHORT",))
        all_codes = [code for batch in plan.batches for code in batch.reason_codes]
        self.assertIn("SPLIT_SHORT_WAIT_CAP", all_codes)
        self.assertTrue(plan.stats["short_wait_within_budget"])
        # The short arrived after the long but is dispatched first (promotion).
        self.assertGreaterEqual(plan.stats["short_promoted_count"], 1)

    def test_cross_group_coalesce_groups_distinct_pace_groups(self) -> None:
        s1 = self._order("S1", 0, 2.0, group="sprint", duration=30)
        s2 = self._order("S2", 1, 3.0, group="pursuit", duration=45)
        cfg = BatchPlannerConfig(
            max_batch_orders=4,
            max_batch_cost_units=50.0,
            max_short_response_wait_cost=20.0,
            cross_group_coalesce=True,
        )
        plan = ReservationBatchPlanner(cfg).plan([s1, s2])
        self.assertEqual(len(plan.batches), 1)
        batch = plan.batches[0]
        self.assertTrue(batch.cross_group)
        self.assertEqual(batch.strategy, "CROSS_GROUP_COALESCE")
        self.assertEqual(set(batch.dispatch_order), {"S1", "S2"})
        self.assertEqual(plan.stats["cross_group_batch_count"], 1)

    def test_cross_group_disabled_respects_group_boundary(self) -> None:
        s1 = self._order("S1", 0, 2.0, group="sprint")
        s2 = self._order("S2", 1, 3.0, group="pursuit")
        cfg = BatchPlannerConfig(cross_group_coalesce=False, max_batch_cost_units=100.0)
        plan = ReservationBatchPlanner(cfg).plan([s1, s2])
        self.assertEqual(len(plan.batches), 2)
        close_codes = [code for b in plan.batches for code in b.reason_codes]
        self.assertIn("SPLIT_GROUP_BOUNDARY", close_codes)

    def test_short_dispatched_before_long_inside_shared_batch(self) -> None:
        short = self._order("SHORT", 0, 2.0, duration=30)
        long_order = self._order("LONG", 1, 12.0, group="endurance", duration=240)
        cfg = BatchPlannerConfig(
            max_batch_orders=4,
            max_batch_cost_units=100.0,
            max_short_response_wait_cost=100.0,
        )
        plan = ReservationBatchPlanner(cfg).plan([short, long_order])
        batch = plan.batches[0]
        self.assertEqual(batch.dispatch_order[0], "SHORT")
        self.assertEqual(batch.process_wait_cost["SHORT"], 0.0)
        self.assertGreater(batch.process_wait_cost["LONG"], 0.0)


class TestCoordinatorBatchEquivalence(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="velo_batch_test_")
        self.coord_orch = VelodromeRankOrchestrator(db_path=Path(self.tmpdir.name) / "coord.sqlite3")
        self.ref_orch = VelodromeRankOrchestrator(db_path=Path(self.tmpdir.name) / "ref.sqlite3")
        self.coordinator = ReservationBatchCoordinator(orchestrator=self.coord_orch)
        self.request = build_peak_batch_request(n_orders=6, seed=20261209)
        self.raw_orders = self.request["orders"]

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_batch_matches_per_order_pipeline_for_every_order(self) -> None:
        report = self.coordinator.run_request(self.request)
        self.assertTrue(report["ok"], msg=json.dumps(report["stats"], ensure_ascii=False))
        self.assertEqual(report["stats"]["successful_orders"], 6)
        by_id = {o["order_id"]: o for o in report["orders"]}

        for raw in self.raw_orders:
            order_id = raw["order_id"]
            batch_out = by_id[order_id]
            self.assertTrue(batch_out["ok"], msg=batch_out.get("error_message"))
            reference = self.ref_orch.rank_pipeline(dict(raw))

            batch_rank = batch_out["pipeline"]["ranking"]
            ref_rank = reference["ranking"]
            self.assertEqual(
                [s["slot_id"] for s in batch_rank["ranked_slots"]],
                [s["slot_id"] for s in ref_rank["ranked_slots"]],
                msg=f"ranking order mismatch for {order_id}",
            )
            batch_probs = {s["slot_id"]: s["calibrated_prob"] for s in batch_rank["ranked_slots"]}
            for slot in ref_rank["ranked_slots"]:
                self.assertLess(
                    abs(batch_probs[slot["slot_id"]] - slot["calibrated_prob"]),
                    1e-9,
                    msg=f"prob mismatch for {order_id} {slot['slot_id']}",
                )

            self.assertEqual(
                [i["slot_id"] for i in batch_out["pipeline"]["diversity_mix"]["items"]],
                [i["slot_id"] for i in reference["diversity_mix"]["items"]],
                msg=f"mix order mismatch for {order_id}",
            )
            batch_kept = batch_out["pipeline"]["maint_rerank"]["kept_slots"]
            ref_kept = reference["maint_rerank"]["kept_slots"]
            self.assertEqual([s["slot_id"] for s in batch_kept], [s["slot_id"] for s in ref_kept])
            batch_scores = {s["slot_id"]: s["final_score"] for s in batch_kept}
            for slot in ref_kept:
                self.assertLess(
                    abs(batch_scores[slot["slot_id"]] - slot["final_score"]),
                    1e-6,
                    msg=f"final score mismatch for {order_id} {slot['slot_id']}",
                )
            self.assertEqual(batch_out["policy_version"], reference["policy_version"])
            self.assertEqual(batch_out["config_hash"], reference["config_hash"])

    def test_batch_decisions_are_journaled_and_chain_valid(self) -> None:
        report = self.coordinator.run_request(self.request)
        self.assertGreaterEqual(len(report["journal_entries"]), report["plan"]["batch_count"])
        chain = self.coord_orch.get_journal_chain()
        self.assertTrue(chain["journal_chain"]["valid"])
        plan_payloads = [
            e["payload"]
            for e in chain["journal_chain"]["entries"]
            if e["payload"].get("kind") == "reservation_batch_plan"
        ]
        self.assertEqual(len(plan_payloads), report["plan"]["batch_count"])
        for payload in plan_payloads:
            self.assertTrue(payload["batch_id"])
            self.assertTrue(payload["strategy"])
            self.assertTrue(payload["order_ids"])
            self.assertIn("reason_codes", payload)

    def test_memory_report_within_two_x_per_order_bound(self) -> None:
        request = build_peak_batch_request(n_orders=16, seed=77)
        report = self.coordinator.run_request(request)
        self.assertTrue(report["ok"])
        memory = report["memory"]
        self.assertIsNotNone(memory["peak_ratio_vs_single_order"])
        self.assertLessEqual(memory["peak_ratio_vs_single_order"], 2.0 + 1e-9)
        self.assertTrue(memory["within_limit"])
        self.assertEqual(memory["limit_ratio"], 2.0)

    def test_dirty_order_is_isolated_without_failing_batch(self) -> None:
        dirty = {
            "order_id": "DIRTY-BIKE",
            "rider": {
                "rider_id": "DIRTY-BIKE",
                "bike_type": "road_freewheel",
                "max_bank_deg": 40,
                "target_pace_group": "sprint",
                "preferred_start_min": 600,
                "preferred_end_min": 720,
            },
            "candidates": [
                {
                    "slot_id": "D1", "pace_group": "sprint", "zone": "sprinter_lane",
                    "start_min": 600, "end_min": 660, "bank_angle_deg": 44.0,
                    "track_humidity_pct": 47.0, "bank_friction_mu": 0.62,
                    "lane_speed_kph": 58.0, "plank_wear_idx": 0.16, "air_density_kgm3": 1.19,
                }
            ],
        }
        good = generate_peak_orders(n_orders=2, seed=5)[0]
        report = self.coordinator.run_request({"run_id": "dirty-isolation", "orders": [dirty, good]})
        by_id = {o["order_id"]: o for o in report["orders"]}
        self.assertFalse(by_id["DIRTY-BIKE"]["ok"])
        self.assertEqual(by_id["DIRTY-BIKE"]["error_code"], "UNSAFE_BIKE_TYPE")
        self.assertTrue(by_id[good["order_id"]]["ok"])
        self.assertEqual(report["stats"]["prep_failed_orders"], 1)
        self.assertFalse(report["ok"])


class TestPolicyVersionedMaintenance(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="velo_policy_batch_")
        self.orch = VelodromeRankOrchestrator(db_path=Path(self.tmpdir.name) / "policy.sqlite3")
        self.coordinator = ReservationBatchCoordinator(orchestrator=self.orch)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _order(self, order_id, slot_id, start, end, seq):
        return {
            "order_id": order_id,
            "enqueue_seq": seq,
            "group_key": "sprint",
            "cost_units": 1.0,
            "duration_min": 60,
            "rider": {
                "rider_id": f"POL-RIDER-{order_id}",
                "bike_type": "track_fixed",
                "max_bank_deg": 48.0,
                "target_pace_group": "sprint",
                "preferred_start_min": 600,
                "preferred_end_min": 1200,
                "fitness_tier": "elite",
                "tire_width_mm": 23.0,
                "tire_pressure_psi": 140.0,
                "top_k": 5,
            },
            "candidates": [
                {
                    "slot_id": slot_id, "pace_group": "sprint", "zone": "all",
                    "start_min": start, "end_min": end, "bank_angle_deg": 44.0,
                    "track_humidity_pct": 47.0, "bank_friction_mu": 0.62,
                    "lane_speed_kph": 58.0, "plank_wear_idx": 0.16, "air_density_kgm3": 1.19,
                }
            ],
            "chunk_size": 1,
            "chunk_seed": 3,
        }

    def test_published_policy_windows_drive_exclusion_and_rollback_restores(self) -> None:
        v1 = self.orch.vault.get_active_policy()
        policy_v2 = dict(v1.policy)
        policy_v2["maint_windows"] = [
            {"window_id": "W1-700", "start_min": 700, "end_min": 760, "zone": "all", "activity": "sanding"}
        ]
        pub2 = self.orch.vault.publish_policy(policy_v2, expected_version=v1.version, author="t", reason="w1")
        hash_v2 = pub2.active_config_hash

        policy_v3 = dict(policy_v2)
        policy_v3["maint_windows"] = policy_v2["maint_windows"] + [
            {"window_id": "W2-900", "start_min": 900, "end_min": 960, "zone": "all", "activity": "patch"}
        ]

        orders = [
            self._order("PA", "SA", 720, 780, 0),
            self._order("PB", "SB", 920, 980, 1),
            self._order("PC", "SC", 920, 980, 2),
        ]
        stale_seen = {"rejected": False}

        def hook(order, seq, batch):
            if order.order_id == "PB":
                pub3 = self.orch.vault.publish_policy(
                    policy_v3, expected_version=2, author="t", reason="w2-mid-batch"
                )
                self.assertEqual(pub3.active_version, 3)
                try:
                    self.orch.vault.publish_policy(
                        policy_v3, expected_version=2, author="t", reason="stale"
                    )
                except StalePolicyCommitError:
                    stale_seen["rejected"] = True
            elif order.order_id == "PC":
                rb = self.orch.vault.rollback_policy(
                    target_version=2, expected_version=3, author="t", reason="rollback-w2"
                )
                self.assertEqual(rb.active_version, 4)
                self.assertEqual(rb.active_config_hash, hash_v2)

        report = self.coordinator.run_orders(orders, run_id="policy-chaos-test", on_order_start=hook)
        by_id = {o["order_id"]: o for o in report.to_dict()["orders"]}

        self.assertEqual(by_id["PA"]["policy_version"], 2)
        self.assertEqual(by_id["PB"]["policy_version"], 3)
        self.assertEqual(by_id["PC"]["policy_version"], 4)
        self.assertTrue(stale_seen["rejected"])

        def excluded_window(order_id, slot_id):
            rows = by_id[order_id]["pipeline"]["maint_rerank"]["excluded_slots"]
            for row in rows:
                if row["slot_id"] == slot_id:
                    return row["window_id"]
            return None

        def kept(order_id, slot_id):
            return any(
                s["slot_id"] == slot_id
                for s in by_id[order_id]["pipeline"]["maint_rerank"]["kept_slots"]
            )

        self.assertEqual(excluded_window("PA", "SA"), "W1-700")
        self.assertEqual(excluded_window("PB", "SB"), "W2-900")
        self.assertTrue(kept("PC", "SC"))
        self.assertIsNone(excluded_window("PC", "SC"))
        self.assertTrue(self.orch.get_journal_chain()["journal_chain"]["valid"])

    def test_invalid_policy_maintenance_window_rejected(self) -> None:
        active = self.orch.vault.get_active_policy()
        bad = dict(active.policy)
        bad["maint_windows"] = [
            {"window_id": "BAD", "start_min": 960, "end_min": 900, "zone": "all"}
        ]
        from velodrome_track_rank.track_policy_vault import PolicyValidationError

        with self.assertRaises(PolicyValidationError) as ctx:
            self.orch.vault.publish_policy(bad, expected_version=active.version, author="t", reason="bad")
        self.assertEqual(ctx.exception.code, "INVALID_MAINT_WINDOW")
        self.assertEqual(self.orch.vault.get_active_policy().version, active.version)

    def test_resolve_maint_windows_precedence(self) -> None:
        policy = {"maint_windows": [{"window_id": "P", "start_min": 700, "end_min": 760, "zone": "all"}]}
        seed = [{"window_id": "SEED", "start_min": 540, "end_min": 600, "zone": "all"}]
        # Omitted request windows -> policy + seed defaults.
        merged = resolve_maint_windows({}, policy, seed)
        self.assertEqual({w["window_id"] for w in merged}, {"P", "SEED"})
        # Explicit request windows -> request + current policy (seed defaults not added).
        merged2 = resolve_maint_windows(
            {"maint_windows": [{"window_id": "REQ", "start_min": 480, "end_min": 540, "zone": "all"}]},
            policy,
            seed,
        )
        self.assertEqual({w["window_id"] for w in merged2}, {"REQ", "P"})
        # No policy windows -> seed defaults.
        merged3 = resolve_maint_windows({}, {}, seed)
        self.assertEqual({w["window_id"] for w in merged3}, {"SEED"})


class TestBatchHTTPAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="velo_batch_http_")
        self.db_path = Path(self.tmpdir.name) / "http.sqlite3"
        self.orch = VelodromeRankOrchestrator(db_path=self.db_path)
        self.server = create_server(host="127.0.0.1", port=0, orchestrator=self.orch)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmpdir.cleanup()

    def _post(self, path, payload):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def _get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_routes_manifest_lists_batch_endpoints(self) -> None:
        code, routes = self._get("/routes")
        self.assertEqual(code, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/track/reservations/batch", paths)
        self.assertIn("/api/track/batch", paths)

    def test_batch_endpoint_and_alias_return_invariant_report(self) -> None:
        payload = build_peak_batch_request(n_orders=4, seed=31)
        code, body = self._post("/api/track/reservations/batch", payload)
        self.assertEqual(code, 200, msg=body)
        self.assertTrue(body["ok"])
        self.assertEqual(body["stats"]["successful_orders"], 4)
        self.assertTrue(body["memory"]["within_limit"])
        self.assertGreaterEqual(body["plan"]["batch_count"], 1)
        self.assertTrue(all(o["ok"] for o in body["orders"]))

        code_alias, alias_body = self._post("/api/track/batch", build_peak_batch_request(n_orders=2, seed=32))
        self.assertEqual(code_alias, 200, msg=alias_body)
        self.assertTrue(alias_body["ok"])
        self.assertEqual(alias_body["stats"]["total_orders"], 2)

    def test_batch_endpoint_rejects_missing_orders(self) -> None:
        code, body = self._post("/api/track/reservations/batch", {"run_id": "empty"})
        self.assertEqual(code, 400)
        self.assertEqual(body["error_code"], "MISSING_BATCH_ORDERS")

    def test_cli_run_fuzz_and_fault_replay_exit_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["--db", str(self.db_path), "run", "--orders", "4", "--seed", "5", "--summary"]), 0)
        run_doc = json.loads(buf.getvalue())
        self.assertTrue(run_doc["ok"])

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            self.assertEqual(cli_main(["fuzz", "--iterations", "4", "--seed", "9"]), 0)
        fuzz_doc = json.loads(buf2.getvalue())
        self.assertTrue(fuzz_doc["passed"])

        buf3 = io.StringIO()
        with contextlib.redirect_stdout(buf3):
            self.assertEqual(cli_main(["fault-replay"]), 0)
        replay_doc = json.loads(buf3.getvalue())
        self.assertTrue(replay_doc["passed"], msg=replay_doc)
        self.assertTrue(all(check["passed"] for check in replay_doc["checks"]))


if __name__ == "__main__":
    unittest.main()
