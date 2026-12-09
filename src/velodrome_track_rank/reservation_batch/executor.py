"""Memory-bounded coordinator that coalesces peak reservation orders and logs decisions.

Execution model
---------------
* Planning is pure and deterministic (:class:`ReservationBatchPlanner`); each planned batch
  records why orders were grouped and the projected short-order wait.
* Each order is still executed as an independent full ranking pipeline.  The active policy
  snapshot (including versioned ``maint_windows``) is re-read per order, so a concurrent
  publish or rollback is observed by every schedule produced after the switch.
* Orders are processed one at a time on the calling thread with candidate chunking and no
  cross-order padding/pooling; heavy intermediates are released before the next order.  A
  single largest-order probe gives the tracemalloc per-order baseline for the 2x SLO report.
* Every batch decision is appended to the SHA-256 hash-chained journal.
"""

from __future__ import annotations

import gc
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from velodrome_track_rank.plank_maint_rerank import merge_maint_windows

from .contracts import (
    BatchError,
    BatchPlan,
    BatchRunReport,
    BatchPlannerConfig,
    MemoryReport,
    OrderBatchOutcome,
    ReservationOrder,
)
from .memory import MemoryMeter, ratio_within_limit
from .planner import ReservationBatchPlanner

if TYPE_CHECKING:
    from velodrome_track_rank.rank_orchestrator import VelodromeRankOrchestrator

OrderStartHook = Callable[[ReservationOrder, int, Any], None]
BatchStartHook = Callable[[Any, int], None]
ResultSink = Callable[[OrderBatchOutcome], None]


def resolve_maint_windows(
    order_payload: Mapping[str, Any],
    policy: Mapping[str, Any],
    seed_defaults: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Resolve the maintenance windows that must exclude slots for one order.

    Precedence: explicit request windows are always honored and merged with the *current*
    policy generation's versioned ``maint_windows``; when the request omits windows, the
    current policy windows take precedence over (and are merged with) the seed defaults.
    """
    policy_windows = policy.get("maint_windows") if isinstance(policy, Mapping) else None
    request_has_windows = (
        "maint_windows" in order_payload and order_payload.get("maint_windows") is not None
    )
    request_windows = order_payload.get("maint_windows") if request_has_windows else None

    if request_has_windows:
        groups: list[Sequence[Mapping[str, Any]] | None] = [request_windows]
        if policy_windows:
            groups.append(policy_windows)
        return merge_maint_windows(*groups)

    if policy_windows:
        return merge_maint_windows(policy_windows, seed_defaults)
    return merge_maint_windows(seed_defaults)


class ReservationBatchCoordinator:
    """Coalesces reservation orders, executes per-order invariant pipelines, and audits plans."""

    def __init__(
        self,
        orchestrator: "VelodromeRankOrchestrator | None" = None,
        planner: ReservationBatchPlanner | None = None,
        *,
        memory_limit_ratio: float = 2.0,
        log_plan_decisions: bool = True,
        baseline_probe: bool = True,
    ) -> None:
        if orchestrator is None:
            # Local import keeps reservation_batch ↔ rank_orchestrator dependency acyclic.
            from velodrome_track_rank.rank_orchestrator import VelodromeRankOrchestrator

            orchestrator = VelodromeRankOrchestrator()
        self.orch = orchestrator
        self.planner = planner or ReservationBatchPlanner()
        self.memory_limit_ratio = float(memory_limit_ratio)
        self.log_plan_decisions = bool(log_plan_decisions)
        self.baseline_probe = bool(baseline_probe)

    # ------------------------------------------------------------------ request entry
    def run_request(self, payload: Mapping[str, Any] | Sequence[Any]) -> dict[str, Any]:
        """Execute a batch request JSON object (or a bare list of order envelopes)."""
        chunk_defaults: dict[str, Any] = {}
        planner_raw: Mapping[str, Any] | None = None
        run_id: str | None = None
        memory_ratio = self.memory_limit_ratio
        verify_invariance = False

        if isinstance(payload, Mapping):
            raw_orders = payload.get("orders") or payload.get("reservations") or payload.get("requests")
            if raw_orders is None:
                raise BatchError(
                    "MISSING_BATCH_ORDERS",
                    "batch request must contain a non-empty 'orders' list",
                )
            planner_raw = payload.get("planner") or payload.get("batch_planner")
            run_id = payload.get("run_id") or payload.get("batch_id")
            for key in ("chunk_size", "chunk_seed", "chunk_order", "pad_empty"):
                if key in payload:
                    chunk_defaults[key] = payload[key]
            memory_cfg = payload.get("memory")
            if isinstance(memory_cfg, Mapping) and memory_cfg.get("limit_ratio") is not None:
                memory_ratio = float(memory_cfg["limit_ratio"])
            verify_invariance = bool(payload.get("verify_invariance", False))
        elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            raw_orders = payload
        else:
            raise BatchError("INVALID_BATCH_REQUEST", "batch request must be a JSON object or list")

        config = BatchPlannerConfig.from_mapping(planner_raw)
        if memory_ratio != self.memory_limit_ratio:
            config = BatchPlannerConfig(
                **{**config.to_dict(), "memory_limit_ratio": memory_ratio}
            )

        report = self.run_orders(
            raw_orders,
            run_id=str(run_id) if run_id else None,
            planner_config=config,
            chunk_defaults=chunk_defaults,
            memory_limit_ratio=memory_ratio,
            verify_invariance=verify_invariance,
        )
        return report.to_dict()

    # ------------------------------------------------------------------ core run
    def run_orders(
        self,
        raw_orders: Sequence[Any],
        *,
        run_id: str | None = None,
        planner_config: BatchPlannerConfig | None = None,
        chunk_defaults: Mapping[str, Any] | None = None,
        memory_limit_ratio: float | None = None,
        verify_invariance: bool = False,
        sink: ResultSink | None = None,
        on_order_start: OrderStartHook | None = None,
        on_batch_start: BatchStartHook | None = None,
        collect_outcomes: bool = True,
    ) -> BatchRunReport:
        """Plan, journal, and execute a sequence of raw order envelopes or ReservationOrder.

        When ``collect_outcomes`` is False the per-order results are only delivered to
        ``sink`` and not retained in the report, giving a true streaming memory profile.
        """
        if not isinstance(raw_orders, Sequence) or isinstance(raw_orders, (str, bytes)):
            raise BatchError("INVALID_BATCH_ORDERS", "orders must be a sequence")
        run_id = run_id or f"peak-{uuid.uuid4().hex[:12]}"
        chunk_defaults = dict(chunk_defaults or {})
        limit_ratio = float(memory_limit_ratio or self.memory_limit_ratio)

        started_at = time.perf_counter()
        meter = MemoryMeter().start()

        # 1. Parse / isolate orders (dirty requests never abort the whole peak batch).
        orders: list[ReservationOrder] = []
        positions: dict[str, int] = {}
        outcomes_by_position: dict[int, OrderBatchOutcome] = {}
        prep_failed = 0
        for index, raw in enumerate(raw_orders):
            if isinstance(raw, ReservationOrder):
                orders.append(raw)
                positions[raw.order_id] = index
                continue
            try:
                order = ReservationOrder.from_raw(
                    raw,
                    index,
                    rider=self.orch.rider_prep.parse_raw_payload(raw["rider"]),
                )
                orders.append(order)
                positions[order.order_id] = index
            except Exception as exc:  # domain validation error -> isolated failed outcome
                prep_failed += 1
                order_hint = (
                    str(raw.get("order_id", f"ORDER-{index:04d}"))
                    if isinstance(raw, Mapping)
                    else f"ORDER-{index:04d}"
                )
                if collect_outcomes:
                    outcomes_by_position[index] = OrderBatchOutcome(
                        order_id=order_hint,
                        sequence=index,
                        ok=False,
                        request_id=None,
                        policy_version=None,
                        config_hash=None,
                        error_code=getattr(exc, "code", "ORDER_PREP_FAILED"),
                        error_message=str(exc),
                    )

        # 2. Deterministic coalescing plan.
        with meter.interval("planning"):
            plan = self.planner.plan(orders, planner_config) if orders else BatchPlan(
                batches=(), config=(planner_config or self.planner.config).to_dict(), stats={}
            )

        # 3. Persist every batch assembly decision to the hash chain.
        journal_refs: list[dict[str, Any]] = []
        if self.log_plan_decisions and plan.batches:
            plan_hash = self.orch.vault.get_active_policy().config_hash
            for decision in plan.batches:
                entry = self.orch.journal.append_decision(
                    entry_id=f"batch-plan:{run_id}:{decision.batch_id}",
                    config_hash=plan_hash,
                    payload={
                        "kind": "reservation_batch_plan",
                        "run_id": run_id,
                        "batch_id": decision.batch_id,
                        "strategy": decision.strategy,
                        "reason_codes": list(decision.reason_codes),
                        "order_ids": list(decision.order_ids),
                        "dispatch_order": list(decision.dispatch_order),
                        "group_keys": list(decision.group_keys),
                        "size_classes": list(decision.size_classes),
                        "member_count": decision.member_count,
                        "cost_units": decision.cost_units,
                        "cross_group": decision.cross_group,
                        "fast_lane": decision.fast_lane,
                        "process_wait_cost": decision.process_wait_cost,
                        "response_wait_cost": decision.response_wait_cost,
                        "plan_stats": plan.stats,
                    },
                )
                journal_refs.append(
                    {"seq": entry.seq, "entry_id": entry.entry_id, "entry_hash": entry.entry_hash}
                )

        orders_by_id = {order.order_id: order for order in orders}

        # 4. Per-order memory baseline: largest order through the same pipeline sans journal.
        baseline_peak = 0
        if self.baseline_probe and orders:
            probe_order = max(orders, key=lambda o: float(o.cost_units))
            probe_windows = resolve_maint_windows(
                probe_order.payload,
                self.orch.vault.get_active_policy().policy,
                self.orch.seed_data.get("default_maint_windows", []),
            )
            probe_chunk = self._chunk_kwargs(probe_order, chunk_defaults)
            gc.collect()
            with meter.interval("baseline_probe"):
                self.orch.rank_pipeline_chunked(
                    {**probe_order.payload, "request_id": f"mem-probe-{probe_order.order_id}"},
                    maint_windows_override=probe_windows,
                    append_journal=False,
                    **probe_chunk,
                )
            baseline_peak = meter.interval_peak_delta.get("baseline_probe", 0)
            gc.collect()

        # 5. Streaming execution in planner dispatch order (short-first within each batch).
        run_seq = 0
        successful_orders = 0
        processing_failed = 0
        for batch_index, decision in enumerate(plan.batches):
            if on_batch_start is not None:
                on_batch_start(decision, batch_index)
            for order_id in decision.dispatch_order:
                order = orders_by_id[order_id]
                if on_order_start is not None:
                    on_order_start(order, run_seq, decision)

                interval_key = f"order:{order.order_id}"
                with meter.interval(interval_key):
                    outcome = self._process_order(
                        order=order,
                        run_id=run_id,
                        chunk_defaults=chunk_defaults,
                        verify_invariance=verify_invariance,
                    )
                outcome = OrderBatchOutcome(
                    **{
                        **outcome.__dict__,
                        "peak_bytes": meter.interval_peak_delta.get(interval_key),
                    }
                )
                if outcome.ok:
                    successful_orders += 1
                else:
                    processing_failed += 1
                if collect_outcomes:
                    outcomes_by_position[positions[order.order_id]] = outcome
                if sink is not None:
                    sink(outcome)
                run_seq += 1

        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        meter.stop()

        if collect_outcomes:
            all_outcomes = tuple(outcomes_by_position[idx] for idx in sorted(outcomes_by_position))
        else:
            all_outcomes = ()
        order_peaks = {
            key[len("order:"):]: peak
            for key, peak in meter.interval_peak_delta.items()
            if key.startswith("order:")
        }
        max_order_peak = max(order_peaks.values(), default=0)
        planning_peak = meter.interval_peak_delta.get("planning", 0)
        # The batch compute footprint is the largest incremental phase peak; execution is
        # strictly sequential with one order in flight, so it stays at the per-order scale.
        batch_peak = max([planning_peak, max_order_peak, baseline_peak], default=0)
        ratio, within_limit = ratio_within_limit(batch_peak, baseline_peak or max_order_peak, limit_ratio)
        memory = MemoryReport(
            traced=True,
            planning_peak_bytes=planning_peak,
            baseline_probe_peak_bytes=baseline_peak,
            max_order_peak_bytes=max_order_peak,
            batch_peak_bytes=batch_peak,
            ratio=ratio,
            limit_ratio=limit_ratio,
            within_limit=within_limit,
            rss_max_kb=MemoryMeter.rss_max_kb(),
            order_peak_bytes=order_peaks,
        )

        total_failed = prep_failed + processing_failed
        report = BatchRunReport(
            run_id=run_id,
            ok=total_failed == 0,
            plan=plan.to_dict(),
            orders=all_outcomes,
            memory=memory.to_dict(),
            journal_entries=tuple(journal_refs),
            stats={
                "total_orders": len(raw_orders),
                "accepted_orders": len(orders),
                "failed_orders": total_failed,
                "prep_failed_orders": prep_failed,
                "processing_failed_orders": processing_failed,
                "successful_orders": successful_orders,
                "batch_count": len(plan.batches),
                "elapsed_ms": round(elapsed_ms, 3),
                "memory_limit_ratio": limit_ratio,
                "memory_within_limit": memory.within_limit,
                "streaming_mode": not collect_outcomes,
            },
        )
        return report

    # ------------------------------------------------------------------ per order
    @staticmethod
    def _chunk_kwargs(order: ReservationOrder, chunk_defaults: Mapping[str, Any]) -> dict[str, Any]:
        chunk_size = order.chunk_size if order.chunk_size is not None else chunk_defaults.get("chunk_size")
        chunk_seed = order.chunk_seed if order.chunk_seed is not None else chunk_defaults.get("chunk_seed")
        chunk_order = order.chunk_order if order.chunk_order is not None else chunk_defaults.get("chunk_order")
        pad_empty = order.pad_empty or bool(chunk_defaults.get("pad_empty", False))
        return {
            "candidate_chunk_size": chunk_size,
            "candidate_chunk_seed": chunk_seed,
            "candidate_chunk_order": list(chunk_order) if chunk_order is not None else None,
            "pad_empty_chunks": pad_empty,
        }

    def _process_order(
        self,
        *,
        order: ReservationOrder,
        run_id: str,
        chunk_defaults: Mapping[str, Any],
        verify_invariance: bool,
    ) -> OrderBatchOutcome:
        chunking = self._chunk_descriptor(order, chunk_defaults)
        # Run-scoped request id keeps the hash-chain entry_id unique across repeated batch
        # runs that reuse the same client order_id; the stable order_id stays in the outcome.
        pipeline_payload = {**order.payload, "request_id": f"{run_id}:{order.order_id}"}
        try:
            # Re-read the active maintenance strategy for THIS order so a concurrent
            # publish/rollback takes effect for every schedule produced afterwards.
            active = self.orch.vault.get_active_policy()
            windows = resolve_maint_windows(
                order.payload,
                active.policy,
                self.orch.seed_data.get("default_maint_windows", []),
            )
            result = self.orch.rank_pipeline_chunked(
                pipeline_payload,
                maint_windows_override=windows,
                **self._chunk_kwargs(order, chunk_defaults),
            )
        except Exception as exc:  # isolate per-order domain failures inside the batch
            return OrderBatchOutcome(
                order_id=order.order_id,
                sequence=order.arrival_seq,
                ok=False,
                request_id=order.effective_request_id,
                policy_version=None,
                config_hash=None,
                error_code=getattr(exc, "code", "BATCH_ORDER_FAILED"),
                error_message=str(exc),
                chunking=chunking,
            )

        invariants = None
        if verify_invariance:
            invariants = self._verify_pipeline_invariance(order, result, windows, run_id)

        return OrderBatchOutcome(
            order_id=order.order_id,
            sequence=order.arrival_seq,
            ok=True,
            request_id=result.get("request_id"),
            policy_version=result.get("policy_version"),
            config_hash=result.get("config_hash"),
            result=result,
            chunking=chunking,
            invariants=invariants,
        )

    @staticmethod
    def _chunk_descriptor(order: ReservationOrder, chunk_defaults: Mapping[str, Any]) -> dict[str, Any]:
        kwargs = ReservationBatchCoordinator._chunk_kwargs(order, chunk_defaults)
        return {
            "chunk_size": kwargs["candidate_chunk_size"],
            "chunk_seed": kwargs["candidate_chunk_seed"],
            "chunk_order": kwargs["candidate_chunk_order"],
            "pad_empty": kwargs["pad_empty_chunks"],
            "chunked": kwargs["candidate_chunk_size"] is not None
            or kwargs["candidate_chunk_order"] is not None,
        }

    def _verify_pipeline_invariance(
        self,
        order: ReservationOrder,
        chunked_result: Mapping[str, Any],
        windows: Sequence[Mapping[str, Any]],
        run_id: str,
    ) -> dict[str, Any]:
        """Cross-check the chunked order against a canonical full-scoring pipeline run."""
        reference_payload = dict(order.payload)
        reference_payload["request_id"] = f"ref-{order.effective_request_id}-{run_id[:8]}"
        reference = self.orch.rank_pipeline_chunked(
            reference_payload,
            maint_windows_override=windows,
            append_journal=True,
        )
        chunk_rank = chunked_result["ranking"]
        full_rank = reference["ranking"]
        chunk_ids = [slot["slot_id"] for slot in chunk_rank["ranked_slots"]]
        full_ids = [slot["slot_id"] for slot in full_rank["ranked_slots"]]
        chunk_probs = {s["slot_id"]: s["calibrated_prob"] for s in chunk_rank["ranked_slots"]}
        full_probs = {s["slot_id"]: s["calibrated_prob"] for s in full_rank["ranked_slots"]}
        max_prob_diff = max(
            (abs(chunk_probs.get(sid, 0.0) - full_probs.get(sid, 0.0)) for sid in full_probs),
            default=0.0,
        )
        chunk_mix = [item["slot_id"] for item in chunked_result["diversity_mix"]["items"]]
        full_mix = [item["slot_id"] for item in reference["diversity_mix"]["items"]]
        chunk_kept = [s["slot_id"] for s in chunked_result["maint_rerank"]["kept_slots"]]
        full_kept = [s["slot_id"] for s in reference["maint_rerank"]["kept_slots"]]
        chunk_scores = {s["slot_id"]: s["final_score"] for s in chunked_result["maint_rerank"]["kept_slots"]}
        full_scores = {s["slot_id"]: s["final_score"] for s in reference["maint_rerank"]["kept_slots"]}
        max_score_diff = max(
            (abs(chunk_scores.get(sid, 0.0) - full_scores.get(sid, 0.0)) for sid in full_scores),
            default=0.0,
        )
        order_match = chunk_ids == full_ids and chunk_mix == full_mix and chunk_kept == full_kept
        passed = order_match and max_prob_diff < 1e-9 and max_score_diff < 1e-6
        return {
            "passed": passed,
            "ranking_order_match": chunk_ids == full_ids,
            "mix_order_match": chunk_mix == full_mix,
            "schedule_order_match": chunk_kept == full_kept,
            "max_calibrated_prob_diff": max_prob_diff,
            "max_final_score_diff": max_score_diff,
        }
