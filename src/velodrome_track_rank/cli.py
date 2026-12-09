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
from velodrome_track_rank.pace_welford_norm import WelfordAccumulator
from velodrome_track_rank.plank_maint_rerank import BatchRerankItem
from velodrome_track_rank.rank_orchestrator import (
    OrchestratorRequestError,
    VelodromeRankOrchestrator,
)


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
