"""Deterministic age/size-aware coalescing planner for evening-peak reservations.

The planner decides *how* orders are assembled into dispatch batches:

* orders are scanned in arrival (``enqueue_seq``) order for determinism;
* batches are closed on member-count or total-cost caps;
* cross-group coalescing is allowed to amortize fixed per-batch work, but a short order's
  batch-completion wait is bounded by ``max_short_response_wait_cost`` (short orders are
  also dispatched first inside each batch);
* every composition decision carries stable reason codes and projected wait costs so the
  coordinator can persist the rationale to the hash-chained journal.

The planner never touches ranking semantics: each order remains an independent pipeline run.
"""

from __future__ import annotations

from typing import Sequence

from .contracts import (
    REASON_CROSS_GROUP_COALESCE,
    REASON_SAME_GROUP_COALESCE,
    REASON_SHORT_FAST_LANE,
    REASON_SPLIT_COST_CAP,
    REASON_SPLIT_GROUP_BOUNDARY,
    REASON_SPLIT_ORDER_CAP,
    REASON_SPLIT_SHORT_WAIT_CAP,
    REASON_SOLO,
    BatchDecision,
    BatchPlan,
    BatchPlannerConfig,
    ReservationOrder,
    SIZE_LONG,
    SIZE_MEDIUM,
    SIZE_SHORT,
    classify_size,
)


class ReservationBatchPlanner:
    """Fairness-first bounded bin-packing with explicit short-order wait protection.

    Dispatch order is short-first SJF with FIFO tie-breaks inside size classes; the fairness
    sequence is then cut into coalesced batches under count/cost/group/wait caps.  This is
    the system's own batch-assembly decision: cross-group packing saves fixed overhead while
    the short fast lane and wait caps keep short orders from waiting behind long ones.
    """

    def __init__(self, config: BatchPlannerConfig | None = None) -> None:
        self.config = config or BatchPlannerConfig()

    def plan(
        self,
        orders: Sequence[ReservationOrder],
        config: BatchPlannerConfig | None = None,
    ) -> BatchPlan:
        """Partition orders into batches; every order appears in exactly one batch."""
        cfg = config or self.config
        cfg.validate()
        arrival_ordered = sorted(orders, key=lambda order: (order.arrival_seq, order.order_id))
        dispatch_sequence = self._fair_dispatch_sequence(arrival_ordered, cfg)
        short_promoted = self._count_short_promotions(arrival_ordered, dispatch_sequence, cfg)

        batches: list[BatchDecision] = []
        committed_cost = 0.0
        cursor = 0
        batch_index = 0
        while cursor < len(dispatch_sequence):
            anchor = dispatch_sequence[cursor]
            cursor += 1
            members: list[ReservationOrder] = [anchor]
            packed_cost = float(anchor.cost_units)
            close_code: str | None = None

            while cursor < len(dispatch_sequence):
                candidate = dispatch_sequence[cursor]

                if len(members) >= cfg.max_batch_orders:
                    close_code = REASON_SPLIT_ORDER_CAP
                    break
                if packed_cost + float(candidate.cost_units) > cfg.max_batch_cost_units + 1e-9:
                    close_code = REASON_SPLIT_COST_CAP
                    break
                if not cfg.cross_group_coalesce and candidate.group_key != members[0].group_key:
                    close_code = REASON_SPLIT_GROUP_BOUNDARY
                    break
                if self._short_response_wait_exceeded(
                    members=members,
                    candidate=candidate,
                    projected_batch_cost=packed_cost + float(candidate.cost_units),
                    cfg=cfg,
                ):
                    close_code = REASON_SPLIT_SHORT_WAIT_CAP
                    break

                members.append(candidate)
                packed_cost += float(candidate.cost_units)
                cursor += 1

            batch_index += 1
            decision = self._build_decision(
                batch_index=batch_index,
                members=members,
                committed_cost=committed_cost,
                close_code=close_code,
                cfg=cfg,
            )
            batches.append(decision)
            committed_cost += decision.cost_units

        stats = self._build_stats(
            tuple(batches), arrival_ordered, cfg, short_promoted=short_promoted
        )
        return BatchPlan(batches=tuple(batches), config=cfg.to_dict(), stats=stats)

    @staticmethod
    def _size_class(order: ReservationOrder, cfg: BatchPlannerConfig) -> str:
        return classify_size(
            float(order.cost_units),
            order.duration_min,
            short_cost_threshold=cfg.short_cost_threshold,
            long_cost_threshold=cfg.long_cost_threshold,
            short_duration_min=cfg.short_duration_min,
            long_duration_min=cfg.long_duration_min,
        )

    def _fair_dispatch_sequence(
        self,
        arrival_ordered: Sequence[ReservationOrder],
        cfg: BatchPlannerConfig,
    ) -> list[ReservationOrder]:
        """Short-first SJF with FIFO tie-breaks; medium/long orders keep arrival order."""
        buckets: dict[str, list[ReservationOrder]] = {
            SIZE_SHORT: [],
            SIZE_MEDIUM: [],
            SIZE_LONG: [],
        }
        for order in arrival_ordered:
            buckets[self._size_class(order, cfg)].append(order)
        buckets[SIZE_SHORT].sort(
            key=lambda o: (float(o.cost_units), o.arrival_seq, o.order_id)
        )
        buckets[SIZE_MEDIUM].sort(
            key=lambda o: (o.arrival_seq, float(o.cost_units), o.order_id)
        )
        buckets[SIZE_LONG].sort(
            key=lambda o: (o.arrival_seq, float(o.cost_units), o.order_id)
        )
        return buckets[SIZE_SHORT] + buckets[SIZE_MEDIUM] + buckets[SIZE_LONG]

    @staticmethod
    def _count_short_promotions(
        arrival_ordered: Sequence[ReservationOrder],
        dispatch_sequence: Sequence[ReservationOrder],
        cfg: BatchPlannerConfig,
    ) -> int:
        """Count short orders dispatched before at least one earlier-arriving non-short."""
        position = {order.order_id: idx for idx, order in enumerate(dispatch_sequence)}
        promoted = 0
        for short_order in arrival_ordered:
            if ReservationBatchPlanner._size_class(short_order, cfg) != SIZE_SHORT:
                continue
            for earlier in arrival_ordered:
                if earlier.arrival_seq >= short_order.arrival_seq:
                    break
                if ReservationBatchPlanner._size_class(earlier, cfg) == SIZE_SHORT:
                    continue
                if position[earlier.order_id] > position[short_order.order_id]:
                    promoted += 1
                    break
        return promoted

    @staticmethod
    def _short_response_wait_exceeded(
        *,
        members: Sequence[ReservationOrder],
        candidate: ReservationOrder,
        projected_batch_cost: float,
        cfg: BatchPlannerConfig,
    ) -> bool:
        """Return True if packing ``candidate`` makes a short member's batch wait too long.

        The wait is measured in cost units (one unit ≈ one candidate-scoring slice) and models
        the coalesced-batch latency: a short order grouped with a costly long order completes
        only when the whole batch's sequential work is finished.  This is the *intra-batch*
        trade-off the planner controls; cross-batch queueing is handled by the short-first
        fairness sequence and reported separately as ``process_wait_cost``.
        """
        short_members = [m for m in members if m.is_short(cfg)]
        if candidate.is_short(cfg):
            short_members.append(candidate)
        if not short_members:
            return False
        return projected_batch_cost > cfg.max_short_response_wait_cost + 1e-9

    def _build_decision(
        self,
        *,
        batch_index: int,
        members: Sequence[ReservationOrder],
        committed_cost: float,
        close_code: str | None,
        cfg: BatchPlannerConfig,
    ) -> BatchDecision:
        order_ids = tuple(o.order_id for o in members)
        group_keys = tuple(o.group_key for o in members)
        size_classes = tuple(o.size_class for o in members)
        batch_cost = sum(float(o.cost_units) for o in members)

        if cfg.short_first_within_batch:
            dispatch = tuple(
                o.order_id
                for o in sorted(
                    members,
                    key=lambda o: (
                        0 if o.is_short(cfg) else 1,
                        float(o.cost_units),
                        o.arrival_seq,
                        o.order_id,
                    ),
                )
            )
        else:
            dispatch = order_ids

        cost_by_id = {o.order_id: float(o.cost_units) for o in members}
        process_wait: dict[str, float] = {}
        cumulative = committed_cost
        for oid in dispatch:
            process_wait[oid] = cumulative
            cumulative += cost_by_id[oid]
        # Batch-local response wait: every member waits for the coalesced batch to finish.
        response_wait = {oid: batch_cost for oid in order_ids}

        distinct_groups = set(group_keys)
        all_short = all(o.is_short(cfg) for o in members)
        if len(members) == 1:
            strategy = REASON_SHORT_FAST_LANE if members[0].is_short(cfg) else REASON_SOLO
        elif len(distinct_groups) > 1:
            strategy = REASON_CROSS_GROUP_COALESCE
        else:
            strategy = REASON_SAME_GROUP_COALESCE

        reason_codes = [strategy]
        if close_code is not None:
            reason_codes.append(close_code)
        if strategy == REASON_CROSS_GROUP_COALESCE:
            reason_codes.append("RESOURCE_SAVING_COALESCE")
        if all_short and len(members) > 1:
            reason_codes.append("SHORT_ONLY_BATCH")

        rationale = self._build_rationale(
            strategy=strategy,
            close_code=close_code,
            members=members,
            distinct_groups=distinct_groups,
            batch_cost=batch_cost,
            cfg=cfg,
            response_wait=response_wait,
        )

        return BatchDecision(
            batch_id=f"B{batch_index:03d}",
            order_ids=order_ids,
            dispatch_order=dispatch,
            group_keys=group_keys,
            size_classes=size_classes,
            member_count=len(members),
            cost_units=batch_cost,
            cross_group=len(distinct_groups) > 1,
            fast_lane=(strategy == REASON_SHORT_FAST_LANE or all_short),
            strategy=strategy,
            reason_codes=tuple(dict.fromkeys(reason_codes)),
            rationale=rationale,
            process_wait_cost=process_wait,
            response_wait_cost=response_wait,
        )

    @staticmethod
    def _build_rationale(
        *,
        strategy: str,
        close_code: str | None,
        members: Sequence[ReservationOrder],
        distinct_groups: set[str],
        batch_cost: float,
        cfg: BatchPlannerConfig,
        response_wait: dict[str, float],
    ) -> str:
        ids = ", ".join(o.order_id for o in members)
        if strategy == REASON_SHORT_FAST_LANE:
            return (
                f"短单 {ids} 进入短单快速通道单独成批，避免等待长单；"
                f"成本 {batch_cost:.1f} <= 短单等待预算 {cfg.max_short_response_wait_cost:.1f}"
            )
        if strategy == REASON_SOLO:
            return f"订单 {ids} 单独 dispatch：容量/等待约束下无可安全拼批的后续订单"
        group_desc = "/".join(sorted(distinct_groups))
        wait_desc = max(response_wait.values())
        text = (
            f"将 {len(members)} 个订单（组别 {group_desc}）拼为一批以摊薄固定开销，"
            f"批成本 {batch_cost:.1f}，短单最大响应等待 {wait_desc:.1f}（预算 "
            f"{cfg.max_short_response_wait_cost:.1f}）"
        )
        if strategy == REASON_CROSS_GROUP_COALESCE:
            text = f"跨组凑批（{group_desc}）：{text}"
        elif strategy == REASON_SAME_GROUP_COALESCE:
            text = f"同组凑批（{group_desc}）：{text}"
        if close_code == REASON_SPLIT_ORDER_CAP:
            text += f"；达到单批订单上限 {cfg.max_batch_orders}，后续订单切下一批"
        elif close_code == REASON_SPLIT_COST_CAP:
            text += f"；达到单批成本上限 {cfg.max_batch_cost_units:.1f}，后续订单切下一批"
        elif close_code == REASON_SPLIT_SHORT_WAIT_CAP:
            text += "；为保护短单等待预算，停止拼入新订单并切批"
        elif close_code == REASON_SPLIT_GROUP_BOUNDARY:
            text += "；跨组凑批被策略关闭，按组别边界切批"
        return text

    @staticmethod
    def _build_stats(
        batches: Sequence[BatchDecision],
        orders: Sequence[ReservationOrder],
        cfg: BatchPlannerConfig,
        *,
        short_promoted: int = 0,
    ) -> dict[str, object]:
        coalesced = [b for b in batches if b.member_count > 1]
        cross_group = [b for b in batches if b.cross_group]
        short_ids = {
            o.order_id for o in orders if ReservationBatchPlanner._size_class(o, cfg) == SIZE_SHORT
        }
        short_response_waits = [
            wait
            for b in batches
            for oid, wait in b.response_wait_cost.items()
            if oid in short_ids
        ]
        short_process_waits = [
            wait
            for b in batches
            for oid, wait in b.process_wait_cost.items()
            if oid in short_ids
        ]
        max_short_response_wait = max(short_response_waits, default=0.0)
        max_short_process_wait = max(short_process_waits, default=0.0)
        total_cost = sum(o.cost_units for o in orders)
        class_counts = {SIZE_SHORT: 0, SIZE_MEDIUM: 0, SIZE_LONG: 0}
        for order in orders:
            class_counts[ReservationBatchPlanner._size_class(order, cfg)] += 1
        return {
            "dispatch_policy": "short_first_sjf_with_fifo_tiebreak_and_bounded_coalescing",
            "total_orders": len(orders),
            "batch_count": len(batches),
            "coalesced_batch_count": len(coalesced),
            "cross_group_batch_count": len(cross_group),
            "solo_batch_count": sum(1 for b in batches if b.member_count == 1),
            "orders_in_coalesced_batches": sum(b.member_count for b in coalesced),
            "fast_lane_batch_count": sum(1 for b in batches if b.fast_lane),
            "short_promoted_count": short_promoted,
            "total_cost_units": round(float(total_cost), 6),
            "max_batch_cost_units": round(max((b.cost_units for b in batches), default=0.0), 6),
            "max_short_process_wait_cost": round(float(max_short_process_wait), 6),
            "max_short_response_wait_cost": round(float(max_short_response_wait), 6),
            "short_wait_budget_cost": cfg.max_short_response_wait_cost,
            "short_wait_within_budget": bool(
                max_short_response_wait <= cfg.max_short_response_wait_cost + 1e-9
            ),
            "distinct_group_keys": sorted({o.group_key for o in orders}),
            "size_class_counts": class_counts,
            "coalescing_savings_note": (
                "coalesced batches share one planner decision and bounded chunked scoring; "
                "per-order pipeline semantics are preserved"
            ),
        }
