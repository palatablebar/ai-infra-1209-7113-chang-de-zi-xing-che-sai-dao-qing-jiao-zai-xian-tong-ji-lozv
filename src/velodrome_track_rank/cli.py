"""Command-line interface for velodrome_track_rank workflows and diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from velodrome_track_rank.bank_safety_ranker import (
    BankSafetyRankerService,
    RankPolicyWeights,
    TrackSlotCandidate,
    helmholtz_free_energy,
    stable_log_sum_exp,
    temperature_scaled_softmax,
)
from velodrome_track_rank.pace_welford_norm import TelemetrySample, WelfordAccumulator
from velodrome_track_rank.plank_maint_rerank import BatchRerankItem
from velodrome_track_rank.rank_orchestrator import (
    OrchestratorRequestError,
    VelodromeRankOrchestrator,
)
from velodrome_track_rank.velodrome_wal_db import StalePolicyCommitError


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _run_demo(args: argparse.Namespace) -> int:
    root = _project_root()
    candidates_doc = json.loads((root / "sample_data/rider_candidates_dirty.json").read_text(encoding="utf-8"))
    maint_doc = json.loads((root / "sample_data/maint_windows_dirty.json").read_text(encoding="utf-8"))
    eval_doc = json.loads((root / "sample_data/pace_eval_cases.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="velo_demo_") as tmpdir:
        db_path = args.db or str(Path(tmpdir) / "demo.sqlite3")
        orch = VelodromeRankOrchestrator(db_path=db_path)

        prep_batch = orch.rider_prep.prepare_batch(candidates_doc["rider_requests"])
        valid_windows = [w for w in maint_doc["maint_windows"] if int(w["start_min"]) < int(w["end_min"])]

        pipeline_outputs = []
        for rider_profile in prep_batch.accepted:
            res = orch.rank_pipeline(
                {
                    "rider": rider_profile.to_dict(),
                    "candidates": candidates_doc["slot_candidates"],
                    "maint_windows": valid_windows,
                }
            )
            pipeline_outputs.append(
                {
                    "rider_id": rider_profile.rider_id,
                    "ood_rejected": res["ranking"]["ood_rejected"],
                    "quota_sum_conserved": res["diversity_mix"]["quota_sum_conserved"],
                    "max_consecutive_run": res["diversity_mix"]["max_consecutive_run"],
                    "kept_slots": [s["slot_id"] for s in res["maint_rerank"]["kept_slots"]],
                    "excluded_slots": res["maint_rerank"]["excluded_slots"],
                    "journal_head": res["journal_entry"]["entry_hash"][:16],
                }
            )

        eval_report = orch.evaluate_cases(eval_doc)
        chain_report = orch.get_journal_chain()
        summary = {
            "mode": "demo",
            "prep_accepted": len(prep_batch.accepted),
            "prep_rejected": [issue.to_dict() for issue in prep_batch.rejected],
            "pipeline_runs": pipeline_outputs,
            "eval_summary": {
                "total_cases": eval_report["eval_report"]["total_cases"],
                "macro_ndcg": eval_report["eval_report"]["macro_ndcg"],
                "macro_mrr": eval_report["eval_report"]["macro_mrr"],
                "mean_ild": eval_report["eval_report"]["mean_ild"],
                "empty_relevant_count": eval_report["eval_report"]["empty_relevant_count"],
                "all_negative_count": eval_report["eval_report"]["all_negative_count"],
            },
            "journal_chain_valid": chain_report["journal_chain"]["valid"],
            "journal_total_entries": chain_report["journal_chain"]["total_entries"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _run_degraded(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="velo_degraded_") as tmpdir:
        db_path = args.db or str(Path(tmpdir) / "degraded.sqlite3")
        orch = VelodromeRankOrchestrator(db_path=db_path)

        # 1. Large offset & zero-variance Welford test
        shifted = WelfordAccumulator("track_humidity_pct", eps=1e-8)
        for offset in (0.001, 0.002, 0.003, 0.004):
            shifted.update(1e6 + offset)
        const_acc = WelfordAccumulator("bank_friction_mu", eps=1e-8)
        for _ in range(5):
            const_acc.update(0.61)

        # 2. Extreme logits stability
        extreme_logits = [500.0, 498.5, -500.0]
        lse = stable_log_sum_exp(extreme_logits)
        probs = temperature_scaled_softmax(extreme_logits, temperature=1.35)

        # 3. OOD free-energy rejection check
        ood_fe = helmholtz_free_energy([-2.8, -3.4, -4.1], temperature=1.35)

        # 4. Stale policy commit rejection check
        active = orch.vault.get_active_policy()
        new_policy = dict(active.policy)
        new_policy["temperature"] = 1.55
        orch.vault.publish_policy(new_policy, expected_version=active.version, author="cli", reason="upgrade")
        stale_rejected = False
        try:
            orch.vault.publish_policy(new_policy, expected_version=active.version, author="cli", reason="stale")
        except Exception:
            stale_rejected = True

        # 5. Half-open boundary and batch invariance check
        items_a = [
            BatchRerankItem("S1", "sprint", "sprinter_lane", 480, 540, 1.0, 0.62, True),
            BatchRerankItem("S2", "pursuit", "stayer_line", 540, 600, 2.0, 0.54, True),
        ]
        items_b = [
            BatchRerankItem("S3", "endurance", "blue_band", 600, 660, 0.5, 0.48, True),
        ]
        windows = [{"window_id": "M1", "start_min": 540, "end_min": 600, "zone": "all", "activity": "sanding"}]
        single_a = orch.reranker.rerank_single("req-a", items_a, windows, 0.08, active.config_hash)
        batch_res = orch.reranker.rerank_batch(
            [("req-a", items_a), ("req-b", items_b)],
            windows,
            0.08,
            active.config_hash,
        )
        max_diff = abs(single_a.kept_slots[0].final_score - batch_res[0].kept_slots[0].final_score)

        # 6. Empty positive eval bucket
        eval_res = orch.evaluate_cases(
            {
                "cases": [
                    {"case_id": "empty_pos", "predicted_items": [{"slot_id": "S1"}], "relevance_by_slot": {}},
                    {"case_id": "all_neg", "predicted_items": [{"slot_id": "S1"}], "relevance_by_slot": {"S1": 0.0}},
                ]
            }
        )

        report = {
            "mode": "degraded",
            "welford_large_offset_var": shifted.variance(),
            "welford_constant_z": const_acc.standardize(0.61),
            "extreme_lse_500": round(lse, 6),
            "extreme_softmax_sum": round(sum(probs), 12),
            "ood_free_energy": round(ood_fe, 6),
            "stale_commit_rejected": stale_rejected,
            "half_open_boundary_kept": [s.slot_id for s in single_a.kept_slots],
            "batch_invariance_max_diff": max_diff,
            "eval_empty_relevant_count": eval_res["eval_report"]["empty_relevant_count"],
            "eval_all_negative_count": eval_res["eval_report"]["all_negative_count"],
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _run_rank(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    orch = VelodromeRankOrchestrator(db_path=args.db)
    if args.top_k is not None:
        payload["top_k"] = args.top_k
    if args.temp is not None:
        payload["temperature"] = args.temp
    result = orch.rank_pipeline(payload)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _run_policy(args: argparse.Namespace) -> int:
    orch = VelodromeRankOrchestrator(db_path=args.db)
    if args.action == "state":
        print(json.dumps(orch.get_policy_state(), indent=2, ensure_ascii=False))
        return 0
    if args.action == "publish":
        if not args.policy_file or args.expected_version is None:
            raise ValueError("--policy-file and --expected-version are required for publish")
        policy_obj = json.loads(Path(args.policy_file).read_text(encoding="utf-8"))
        res = orch.publish_policy(
            {
                "expected_version": args.expected_version,
                "policy": policy_obj,
                "author": args.author,
                "reason": args.reason,
            }
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.action == "rollback":
        if args.target_version is None or args.expected_version is None:
            raise ValueError("--target-version and --expected-version are required for rollback")
        res = orch.rollback_policy(
            {
                "target_version": args.target_version,
                "expected_version": args.expected_version,
                "author": args.author,
                "reason": args.reason,
            }
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    raise ValueError(f"unsupported policy action: {args.action}")


def _run_eval(args: argparse.Namespace) -> int:
    root = _project_root()
    input_path = Path(args.input) if args.input else (root / "sample_data/pace_eval_cases.json")
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    orch = VelodromeRankOrchestrator(db_path=args.db)
    result = orch.evaluate_cases(payload)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _run_batch_run(args: argparse.Namespace) -> int:
    """Run the coalesced reservation batch engine on a JSON file or a generated peak load."""
    if args.input:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    else:
        from velodrome_track_rank.reservation_batch import build_peak_batch_request

        payload = build_peak_batch_request(n_orders=args.orders, seed=args.seed)

    with tempfile.TemporaryDirectory(prefix="velo_batch_run_") as tmpdir:
        db_path = args.db or str(Path(tmpdir) / "batch_run.sqlite3")
        orch = VelodromeRankOrchestrator(db_path=db_path)
        report = orch.run_reservation_batch(payload)

    if args.summary:
        summary = {
            "mode": "run",
            "run_id": report["run_id"],
            "ok": report["ok"],
            "stats": report["stats"],
            "plan_stats": report["plan"]["stats"],
            "memory": report["memory"],
            "journal_plan_entries": len(report["journal_entries"]),
            "orders": [
                {
                    "order_id": order["order_id"],
                    "ok": order["ok"],
                    "policy_version": order["policy_version"],
                    "chunked": order["chunking"].get("chunked", False),
                    "kept_count": (
                        len(order["pipeline"]["maint_rerank"]["kept_slots"])
                        if order["pipeline"]
                        else 0
                    ),
                    "error_code": order["error_code"],
                }
                for order in report["orders"]
            ],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


def _run_batch_bench(args: argparse.Namespace) -> int:
    """Benchmark single-order vs coalesced streaming memory, throughput, and chunk invariance."""
    import tracemalloc

    from velodrome_track_rank.reservation_batch import (
        ReservationBatchCoordinator,
        compare_chunk_variants,
        generate_peak_orders,
    )

    root = _project_root()
    seed_doc = json.loads((root / "configs/track_slot_seed.json").read_text(encoding="utf-8"))
    ref_samples = seed_doc["reference_telemetry"]
    orders_raw = generate_peak_orders(n_orders=args.orders, seed=args.seed)

    def _norm_map(orch: VelodromeRankOrchestrator, candidates: Sequence[dict]) -> dict:
        return {
            str(c["slot_id"]): orch.normalizer.transform_single(
                TelemetrySample(
                    slot_id=str(c["slot_id"]),
                    track_humidity_pct=float(c["track_humidity_pct"]),
                    bank_friction_mu=float(c["bank_friction_mu"]),
                    lane_speed_kph=float(c["lane_speed_kph"]),
                    plank_wear_idx=float(c["plank_wear_idx"]),
                    air_density_kgm3=float(c["air_density_kgm3"]),
                )
            )
            for c in candidates
        }

    # Mode 1: canonical per-order pipeline loop (the "逐单" baseline), results dropped.
    with tempfile.TemporaryDirectory(prefix="velo_bench_single_") as tmp_single:
        orch_single = VelodromeRankOrchestrator(db_path=Path(tmp_single) / "single.sqlite3")
        tracemalloc.start(25)
        gc_collect()
        tracemalloc.reset_peak()
        t0 = time_perf()
        single_slots = 0
        for index, order in enumerate(orders_raw):
            payload = dict(order)
            payload["request_id"] = f"bench-single-{args.seed}-{index}"
            result = orch_single.rank_pipeline(payload)
            single_slots += len(order["candidates"])
            _ = result
        single_elapsed = time_perf() - t0
        _, single_peak = tracemalloc.get_traced_memory()
        del orch_single
        gc_collect()

    # Mode 2: coalesced coordinator streaming pass (outcomes counted, not retained).
    with tempfile.TemporaryDirectory(prefix="velo_bench_batch_") as tmp_batch:
        orch_batch = VelodromeRankOrchestrator(db_path=Path(tmp_batch) / "batch.sqlite3")
        coordinator = ReservationBatchCoordinator(orchestrator=orch_batch)
        sink_count = {"orders": 0, "kept": 0}

        def _sink(outcome: Any) -> None:
            sink_count["orders"] += 1
            if outcome.ok and outcome.result is not None:
                sink_count["kept"] += len(outcome.result["maint_rerank"]["kept_slots"])

        tracemalloc.reset_peak()
        t0 = time_perf()
        report = coordinator.run_orders(
            orders_raw,
            run_id=f"bench-batch-{args.seed}",
            collect_outcomes=False,
            sink=_sink,
        )
        batch_elapsed = time_perf() - t0
        _, batch_peak = tracemalloc.get_traced_memory()
        batch_memory = report.memory
        del orch_batch, coordinator
        gc_collect()

    # Chunk/shuffle/pad invariance on a representative subset of orders.
    invariance_cases = []
    invariance_passed = True
    with tempfile.TemporaryDirectory(prefix="velo_bench_inv_") as tmp_inv:
        orch_inv = VelodromeRankOrchestrator(db_path=Path(tmp_inv) / "inv.sqlite3")
        active = orch_inv.vault.get_active_policy()
        weights = RankPolicyWeights.from_policy_dict(active.policy)
        for order in orders_raw[: min(4, len(orders_raw))]:
            rider = orch_inv.rider_prep.parse_raw_payload(order["rider"])
            candidates = [TrackSlotCandidate.from_mapping(c) for c in order["candidates"]]
            norm_map = _norm_map(orch_inv, order["candidates"])
            cmp_report = compare_chunk_variants(
                rider,
                candidates,
                norm_map,
                weights,
                active.config_hash,
                chunk_sizes=(1, 2, 3, max(1, min(6, len(candidates)))),
                seeds=(args.seed, args.seed + 1),
            )
            invariance_cases.append(
                {
                    "order_id": order["order_id"],
                    "passed": cmp_report["passed"],
                    "max_abs_prob_diff": cmp_report["max_abs_prob_diff"],
                    "max_abs_logit_diff": cmp_report["max_abs_logit_diff"],
                    "order_mismatches": cmp_report["order_mismatches"],
                    "variant_count": cmp_report["variant_count"],
                }
            )
            invariance_passed = invariance_passed and cmp_report["passed"]

    memory_ratio = batch_peak / single_peak if single_peak > 0 else None
    memory_slo_passed = memory_ratio is not None and memory_ratio <= 2.0
    total_slots = sum(len(o["candidates"]) for o in orders_raw)
    bench_report = {
        "mode": "bench",
        "seed": args.seed,
        "orders": len(orders_raw),
        "candidate_slots": total_slots,
        "single_order": {
            "elapsed_ms": round(single_elapsed * 1000, 2),
            "orders_per_sec": round(len(orders_raw) / max(single_elapsed, 1e-9), 2),
            "slots_per_sec": round(total_slots / max(single_elapsed, 1e-9), 2),
            "tracemalloc_peak_bytes": single_peak,
        },
        "coalesced_batch": {
            "elapsed_ms": round(batch_elapsed * 1000, 2),
            "orders_per_sec": round(sink_count["orders"] / max(batch_elapsed, 1e-9), 2),
            "slots_per_sec": round(total_slots / max(batch_elapsed, 1e-9), 2),
            "tracemalloc_peak_bytes": batch_peak,
            "peak_ratio_vs_single": round(memory_ratio, 4) if memory_ratio is not None else None,
            "memory_slo_limit_ratio": 2.0,
            "memory_slo_passed": memory_slo_passed,
            "coordinator_memory_report": batch_memory,
            "plan_stats": report.plan["stats"],
            "sink_orders": sink_count["orders"],
            "sink_kept_slots": sink_count["kept"],
        },
        "chunk_invariance": {"passed": invariance_passed, "cases": invariance_cases},
        "overall_passed": memory_slo_passed and invariance_passed and report.stats["failed_orders"] == 0,
    }
    print(json.dumps(bench_report, indent=2, ensure_ascii=False))
    return 0 if bench_report["overall_passed"] else 1


def _run_fuzz(args: argparse.Namespace) -> int:
    """Adversarial randomized chunk/padding/planner/policy-chaos verification."""
    import random

    from velodrome_track_rank.reservation_batch import (
        BatchPlannerConfig,
        ReservationBatchPlanner,
        ReservationOrder,
        compare_chunk_variants,
        generate_fuzz_order,
    )

    rng = random.Random(args.seed)
    failures: list[dict[str, Any]] = []
    chunk_variants_checked = 0
    coordinator_runs = 0
    policy_events: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="velo_fuzz_") as tmpdir:
        orch = VelodromeRankOrchestrator(db_path=Path(tmpdir) / "fuzz.sqlite3")
        active = orch.vault.get_active_policy()
        expected_version = active.version

        for iteration in range(args.iterations):
            n_orders = rng.randint(1, 6)
            raw_orders = [generate_fuzz_order(rng, iteration * 100 + j) for j in range(n_orders)]

            # 1) Chunk/shuffle/pad invariance on the first order.
            order0 = raw_orders[0]
            rider0 = orch.rider_prep.parse_raw_payload(order0["rider"])
            cands0 = [TrackSlotCandidate.from_mapping(c) for c in order0["candidates"]]
            norm_map0 = {
                c.slot_id: orch.normalizer.transform_single(
                    TelemetrySample(
                        slot_id=c.slot_id,
                        track_humidity_pct=c.track_humidity_pct,
                        bank_friction_mu=c.bank_friction_mu,
                        lane_speed_kph=c.lane_speed_kph,
                        plank_wear_idx=c.plank_wear_idx,
                        air_density_kgm3=c.air_density_kgm3,
                    )
                )
                for c in cands0
            }
            weights = RankPolicyWeights.from_policy_dict(active.policy)
            cmp_report = compare_chunk_variants(
                rider0,
                cands0,
                norm_map0,
                weights,
                active.config_hash,
                chunk_sizes=(1, 2, 3, max(1, min(6, len(cands0)))),
                seeds=(rng.randint(0, 10**6),),
            )
            chunk_variants_checked += cmp_report["variant_count"]
            if not cmp_report["passed"]:
                failures.append({"iteration": iteration, "kind": "CHUNK_INVARIANCE", "detail": cmp_report})

            # 2) Planner partition coverage and budget invariants.
            parsed_orders = [
                ReservationOrder.from_raw(
                    raw,
                    j,
                    rider=orch.rider_prep.parse_raw_payload(raw["rider"]),
                )
                for j, raw in enumerate(raw_orders)
            ]
            plan = ReservationBatchPlanner(
                BatchPlannerConfig(
                    max_batch_orders=4,
                    max_batch_cost_units=16.0,
                    max_short_response_wait_cost=12.0,
                )
            ).plan(parsed_orders)
            member_ids = [oid for batch in plan.batches for oid in batch.order_ids]
            expected_ids = [o.order_id for o in parsed_orders]
            if sorted(member_ids) != sorted(expected_ids) or len(member_ids) != len(set(member_ids)):
                failures.append(
                    {"iteration": iteration, "kind": "PARTITION_COVERAGE", "members": member_ids, "expected": expected_ids}
                )
            if not plan.stats["short_wait_within_budget"]:
                failures.append(
                    {
                        "iteration": iteration,
                        "kind": "SHORT_WAIT_BUDGET",
                        "max_wait": plan.stats["max_short_response_wait_cost"],
                    }
                )

            # 3) Full coordinator run (per-order isolation + current policy windows).
            run_report = orch.run_reservation_batch(
                {
                    "run_id": f"fuzz-{args.seed}-{iteration}",
                    "orders": raw_orders,
                    "planner": {"max_batch_orders": 4, "max_batch_cost_units": 16.0},
                }
            )
            coordinator_runs += 1
            for order_out in run_report["orders"]:
                if not order_out["ok"]:
                    failures.append(
                        {
                            "iteration": iteration,
                            "kind": "ORDER_FAILED",
                            "order_id": order_out["order_id"],
                            "code": order_out["error_code"],
                            "message": order_out["error_message"],
                        }
                    )

            # 4) Periodic concurrent-style policy publish + stale rejection + rollback.
            if iteration % 15 == 14:
                new_policy = dict(active.policy)
                new_policy["maint_windows"] = [
                    {
                        "window_id": f"FUZZ-WINDOW-{iteration}",
                        "start_min": 700,
                        "end_min": 760,
                        "zone": "all",
                        "activity": "fuzz_maintenance",
                    }
                ]
                publish = orch.vault.publish_policy(
                    new_policy, expected_version=expected_version, author="fuzz", reason="chaos-publish"
                )
                expected_version = publish.active_version
                active = orch.vault.get_active_policy()

                stale_rejected = False
                try:
                    orch.vault.publish_policy(
                        new_policy, expected_version=expected_version - 1, author="fuzz", reason="stale"
                    )
                except StalePolicyCommitError:
                    stale_rejected = True
                policy_events.append({"iteration": iteration, "action": "publish+stale", "stale_rejected": stale_rejected})
                if not stale_rejected:
                    failures.append({"iteration": iteration, "kind": "STALE_NOT_REJECTED"})

                rollback = orch.vault.rollback_policy(
                    target_version=1,
                    expected_version=expected_version,
                    author="fuzz",
                    reason="chaos-rollback",
                )
                expected_version = rollback.active_version
                active = orch.vault.get_active_policy()
                policy_events.append({"iteration": iteration, "action": "rollback-to-1", "version": expected_version})

        chain_report = orch.get_journal_chain()
        chain_valid = bool(chain_report["journal_chain"]["valid"])

    fuzz_report = {
        "mode": "fuzz",
        "seed": args.seed,
        "iterations": args.iterations,
        "coordinator_runs": coordinator_runs,
        "chunk_variants_checked": chunk_variants_checked,
        "policy_events": policy_events,
        "journal_chain_valid": chain_valid,
        "failure_count": len(failures),
        "failures": failures[:20],
        "passed": not failures and chain_valid,
    }
    print(json.dumps(fuzz_report, indent=2, ensure_ascii=False))
    return 0 if fuzz_report["passed"] else 1


def _run_fault_replay(args: argparse.Namespace) -> int:
    """Scripted concurrency scenario: policy publish/rollback mid-batch must drive exclusions."""
    import threading

    from velodrome_track_rank.reservation_batch import ReservationBatchCoordinator

    def _slot(slot_id: str, start: int, end: int, group: str = "sprint") -> dict[str, Any]:
        return {
            "slot_id": slot_id,
            "pace_group": group,
            "zone": "all",
            "start_min": start,
            "end_min": end,
            "bank_angle_deg": 44.0,
            "track_humidity_pct": 47.0,
            "bank_friction_mu": 0.62,
            "lane_speed_kph": 58.0,
            "plank_wear_idx": 0.16,
            "air_density_kgm3": 1.19,
            "lead_hours": 1.0,
            "base_logit_bias": 0.2,
        }

    def _order(order_id: str, slot: dict[str, Any], seq: int) -> dict[str, Any]:
        return {
            "order_id": order_id,
            "enqueue_seq": seq,
            "group_key": "sprint",
            "cost_units": 1.0,
            "duration_min": 60,
            "rider": {
                "rider_id": f"REPLAY-RIDER-{order_id}",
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
            "candidates": [slot],
            "chunk_size": 1,
            "chunk_seed": 11,
            "pad_empty": True,
        }

    orders = [
        _order("REPLAY-A", _slot("REPLAY-SLOT-A", 720, 780), 0),
        _order("REPLAY-B", _slot("REPLAY-SLOT-B", 920, 980), 1),
        _order("REPLAY-C", _slot("REPLAY-SLOT-C", 920, 980), 2),
        _order("REPLAY-D", _slot("REPLAY-SLOT-D", 1000, 1060), 3),
    ]

    checks: list[dict[str, Any]] = []
    stale_thread_result: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="velo_fault_replay_") as tmpdir:
        orch = VelodromeRankOrchestrator(db_path=Path(tmpdir) / "fault_replay.sqlite3")
        v1 = orch.vault.get_active_policy()

        policy_v2 = dict(v1.policy)
        policy_v2["maint_windows"] = [
            {"window_id": "REPLAY-W1-700", "start_min": 700, "end_min": 760, "zone": "all", "activity": "evening_sanding"}
        ]
        pub_v2 = orch.vault.publish_policy(policy_v2, expected_version=v1.version, author="replay", reason="add W1")
        hash_v2 = pub_v2.active_config_hash

        policy_v3 = dict(policy_v2)
        policy_v3["maint_windows"] = policy_v2["maint_windows"] + [
            {"window_id": "REPLAY-W2-900", "start_min": 900, "end_min": 960, "zone": "all", "activity": "resin_patch"}
        ]

        coordinator = ReservationBatchCoordinator(orchestrator=orch)

        def _on_order_start(order: Any, seq: int, batch: Any) -> None:
            if order.order_id == "REPLAY-B":
                pub_v3 = orch.vault.publish_policy(
                    policy_v3, expected_version=2, author="replay", reason="concurrent add W2"
                )
                checks.append(
                    {"name": "publish_v3_mid_batch", "passed": pub_v3.active_version == 3, "detail": pub_v3.to_dict()}
                )

                # A genuinely concurrent stale writer must be rejected by the optimistic lock.
                def _stale_writer() -> None:
                    try:
                        orch.vault.publish_policy(
                            policy_v3, expected_version=2, author="replay_stale", reason="stale concurrent"
                        )
                        stale_thread_result["rejected"] = False
                    except StalePolicyCommitError:
                        stale_thread_result["rejected"] = True
                    except Exception as exc:  # pragma: no cover - diagnostic
                        stale_thread_result["rejected"] = False
                        stale_thread_result["error"] = str(exc)

                worker = threading.Thread(target=_stale_writer, daemon=True)
                worker.start()
                worker.join(timeout=5)
                checks.append(
                    {
                        "name": "concurrent_stale_publish_rejected",
                        "passed": bool(stale_thread_result.get("rejected")),
                        "detail": stale_thread_result,
                    }
                )
            elif order.order_id == "REPLAY-C":
                rb = orch.vault.rollback_policy(
                    target_version=2, expected_version=3, author="replay", reason="rollback W2"
                )
                checks.append(
                    {
                        "name": "rollback_to_v2_mid_batch",
                        "passed": rb.active_version == 4 and rb.active_config_hash == hash_v2,
                        "detail": {"active_version": rb.active_version, "hash_matches_v2": rb.active_config_hash == hash_v2},
                    }
                )

        report = coordinator.run_orders(
            orders,
            run_id="fault-replay-scenario",
            on_order_start=_on_order_start,
        )
        by_id = {order["order_id"]: order for order in report.to_dict()["orders"]}

        def _excluded_window(order_id: str) -> str | None:
            order_out = by_id[order_id]
            if not order_out["ok"]:
                return None
            excluded = order_out["pipeline"]["maint_rerank"]["excluded_slots"]
            for row in excluded:
                if row.get("slot_id") == f"REPLAY-SLOT-{order_id[-1]}":
                    return str(row.get("window_id"))
            return None

        def _kept(order_id: str, slot_id: str) -> bool:
            order_out = by_id[order_id]
            if not order_out["ok"]:
                return False
            return any(s["slot_id"] == slot_id for s in order_out["pipeline"]["maint_rerank"]["kept_slots"])

        checks.append(
            {
                "name": "order_A_uses_v2_and_excludes_W1",
                "passed": by_id["REPLAY-A"]["policy_version"] == 2
                and _excluded_window("REPLAY-A") == "REPLAY-W1-700",
                "detail": {
                    "policy_version": by_id["REPLAY-A"]["policy_version"],
                    "excluded_window": _excluded_window("REPLAY-A"),
                },
            }
        )
        checks.append(
            {
                "name": "order_B_after_switch_uses_v3_and_excludes_W2",
                "passed": by_id["REPLAY-B"]["policy_version"] == 3
                and _excluded_window("REPLAY-B") == "REPLAY-W2-900",
                "detail": {
                    "policy_version": by_id["REPLAY-B"]["policy_version"],
                    "excluded_window": _excluded_window("REPLAY-B"),
                },
            }
        )
        checks.append(
            {
                "name": "order_C_after_rollback_restores_v2_windows_keeps_W2_slot",
                "passed": by_id["REPLAY-C"]["policy_version"] == 4
                and _kept("REPLAY-C", "REPLAY-SLOT-C")
                and _excluded_window("REPLAY-C") is None,
                "detail": {
                    "policy_version": by_id["REPLAY-C"]["policy_version"],
                    "kept": _kept("REPLAY-C", "REPLAY-SLOT-C"),
                    "excluded_window": _excluded_window("REPLAY-C"),
                },
            }
        )
        checks.append(
            {
                "name": "order_D_uses_current_rollback_version_and_keeps_control_slot",
                "passed": by_id["REPLAY-D"]["policy_version"] == 4
                and _kept("REPLAY-D", "REPLAY-SLOT-D"),
                "detail": {
                    "policy_version": by_id["REPLAY-D"]["policy_version"],
                    "kept": _kept("REPLAY-D", "REPLAY-SLOT-D"),
                },
            }
        )
        chain = orch.get_journal_chain()
        checks.append(
            {
                "name": "journal_hash_chain_valid",
                "passed": bool(chain["journal_chain"]["valid"]),
                "detail": {"total_entries": chain["journal_chain"]["total_entries"]},
            }
        )

    passed = all(check["passed"] for check in checks)
    replay_report = {"mode": "fault-replay", "passed": passed, "checks": checks}
    print(json.dumps(replay_report, indent=2, ensure_ascii=False))
    return 0 if passed else 1


def gc_collect() -> None:
    import gc

    gc.collect()


def time_perf() -> float:
    import time

    return time.perf_counter()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="velodrome_track_rank.cli",
        description="Indoor wooden velodrome track slot ranking, diversity mixing, and maintenance scheduling CLI",
    )
    parser.add_argument("--db", help="Path to SQLite WAL database file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full sample ranking, diversity, maintenance, and eval demonstration")
    p_demo.set_defaults(func=_run_demo)

    p_deg = sub.add_parser("degraded", help="Run degraded numerical, OOD, boundary, and stale-lock verification")
    p_deg.set_defaults(func=_run_degraded)

    p_rank = sub.add_parser("rank", help="Rank candidate track slots from a JSON request file")
    p_rank.add_argument("--input", required=True, help="Path to JSON payload with rider, candidates, maint_windows")
    p_rank.add_argument("--top-k", type=int, help="Override top_k slot count")
    p_rank.add_argument("--temp", type=float, help="Override Softmax temperature")
    p_rank.set_defaults(func=_run_rank)

    p_pol = sub.add_parser("policy", help="Inspect, publish, or rollback versioned ranking policy")
    p_pol.add_argument("action", choices=["state", "publish", "rollback"])
    p_pol.add_argument("--policy-file", help="Path to policy JSON for publish")
    p_pol.add_argument("--expected-version", type=int, help="Optimistic lock expected active version")
    p_pol.add_argument("--target-version", type=int, help="Historical version to rollback to")
    p_pol.add_argument("--author", default="cli_operator")
    p_pol.add_argument("--reason", default="cli_transition")
    p_pol.set_defaults(func=_run_policy)

    p_eval = sub.add_parser("eval", help="Evaluate offline ranking metrics (NDCG@k, MRR, ILD)")
    p_eval.add_argument("--input", help="Path to evaluation cases JSON")
    p_eval.set_defaults(func=_run_eval)

    p_run = sub.add_parser("run", help="Run the peak reservation coalescing batch engine")
    p_run.add_argument("--input", help="Path to a batch request JSON with an 'orders' list")
    p_run.add_argument("--orders", type=int, default=12, help="Generated order count when --input is absent")
    p_run.add_argument("--seed", type=int, default=20261209, help="Deterministic workload seed")
    p_run.add_argument("--summary", action="store_true", help="Print a compact summary instead of the full report")
    p_run.set_defaults(func=_run_batch_run)

    p_bench = sub.add_parser("bench", help="Benchmark batch vs per-order memory, throughput, and chunk invariance")
    p_bench.add_argument("--orders", type=int, default=24, help="Generated order count")
    p_bench.add_argument("--seed", type=int, default=20261209, help="Deterministic workload seed")
    p_bench.set_defaults(func=_run_batch_bench)

    p_fuzz = sub.add_parser("fuzz", help="Randomized chunk/padding/planner/policy-chaos adversarial verification")
    p_fuzz.add_argument("--iterations", type=int, default=60, help="Number of randomized iterations")
    p_fuzz.add_argument("--seed", type=int, default=20261209, help="Random seed")
    p_fuzz.set_defaults(func=_run_fuzz)

    p_replay = sub.add_parser("fault-replay", help="Replay concurrent policy switch/rollback maintenance exclusion scenario")
    p_replay.add_argument("--seed", type=int, default=7, help="Scenario seed (reserved)")
    p_replay.set_defaults(func=_run_fault_replay)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OrchestratorRequestError, ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
