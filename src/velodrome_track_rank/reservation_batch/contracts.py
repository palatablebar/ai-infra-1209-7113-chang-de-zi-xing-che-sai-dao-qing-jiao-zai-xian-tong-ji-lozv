"""Contracts for evening-peak reservation coalescing and bounded-memory batch execution.

The subsystem treats every reservation order as an independent per-order ranking problem:
coalescing only decides dispatch grouping and resource bounds, while every order's safety
scores, pace dispersal order, and final schedule remain exactly the single-order result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

# Size classes used by the fairness-aware coalescing planner.
SIZE_SHORT = "short"
SIZE_MEDIUM = "medium"
SIZE_LONG = "long"

# Stable decision reason codes persisted to the hash-chained journal.
REASON_ANCHOR = "BATCH_ANCHOR"
REASON_SOLO = "SOLO_DISPATCH"
REASON_SHORT_FAST_LANE = "SHORT_FAST_LANE"
REASON_SAME_GROUP_COALESCE = "SAME_GROUP_COALESCE"
REASON_CROSS_GROUP_COALESCE = "CROSS_GROUP_COALESCE"
REASON_SPLIT_ORDER_CAP = "SPLIT_ORDER_CAP"
REASON_SPLIT_COST_CAP = "SPLIT_COST_CAP"
REASON_SPLIT_SHORT_WAIT_CAP = "SPLIT_SHORT_WAIT_CAP"
REASON_SPLIT_GROUP_BOUNDARY = "SPLIT_GROUP_BOUNDARY"


class BatchError(ValueError):
    """Raised when a coalesced reservation batch violates a domain or resource invariant."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        self.code = code
        self.raw_message = message
        self.status_code = status_code
        super().__init__(f"[{code}] {message}")


def classify_size(
    cost_units: float,
    duration_min: int | float | None = None,
    *,
    short_cost_threshold: float = 4.0,
    long_cost_threshold: float = 12.0,
    short_duration_min: int = 60,
    long_duration_min: int = 180,
) -> str:
    """Classify an order as short/medium/long from compute cost and booking duration."""
    cost = float(cost_units or 0.0)
    duration = float(duration_min) if duration_min is not None else None
    is_short = cost <= short_cost_threshold or (
        duration is not None and duration <= short_duration_min
    )
    is_long = cost >= long_cost_threshold or (
        duration is not None and duration >= long_duration_min
    )
    if is_short and not is_long:
        return SIZE_SHORT
    if is_long and not is_short:
        return SIZE_LONG
    if is_short and is_long:
        # A very costly but very short booking is governed by compute cost.
        return SIZE_LONG if cost >= long_cost_threshold else SIZE_SHORT
    return SIZE_MEDIUM


@dataclass(frozen=True)
class BatchPlannerConfig:
    """Tunable packing, fairness, and cross-group coalescing policy."""

    max_batch_orders: int = 4
    max_batch_cost_units: float = 16.0
    short_cost_threshold: float = 4.0
    long_cost_threshold: float = 12.0
    short_duration_min: int = 60
    long_duration_min: int = 180
    cross_group_coalesce: bool = True
    max_short_response_wait_cost: float = 12.0
    short_first_within_batch: bool = True
    memory_limit_ratio: float = 2.0

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "BatchPlannerConfig":
        if not raw:
            return cls()
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key in known and value is not None:
                kwargs[key] = value
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.max_batch_orders < 1:
            raise BatchError("INVALID_PLANNER_CONFIG", "max_batch_orders must be >= 1")
        if self.max_batch_cost_units <= 0:
            raise BatchError("INVALID_PLANNER_CONFIG", "max_batch_cost_units must be > 0")
        if self.max_short_response_wait_cost <= 0:
            raise BatchError("INVALID_PLANNER_CONFIG", "max_short_response_wait_cost must be > 0")
        if self.memory_limit_ratio < 1.0:
            raise BatchError("INVALID_PLANNER_CONFIG", "memory_limit_ratio must be >= 1.0")
        if self.short_cost_threshold > self.long_cost_threshold:
            raise BatchError("INVALID_PLANNER_CONFIG", "short cost threshold must be <= long threshold")

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class ReservationOrder:
    """One peak-hour reservation request together with its scheduling and chunking hints."""

    order_id: str
    payload: dict[str, Any]
    arrival_seq: int = 0
    arrival_time: float = 0.0
    group_key: str = "default"
    cost_units: float = 1.0
    duration_min: int | None = None
    size_class: str = SIZE_MEDIUM
    request_id: str | None = None
    chunk_size: int | None = None
    chunk_seed: int | None = None
    chunk_order: tuple[int, ...] | None = None
    pad_empty: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_request_id(self) -> str:
        return self.request_id or self.order_id

    def is_short(self, cfg: BatchPlannerConfig) -> bool:
        return classify_size(
            self.cost_units,
            self.duration_min,
            short_cost_threshold=cfg.short_cost_threshold,
            long_cost_threshold=cfg.long_cost_threshold,
            short_duration_min=cfg.short_duration_min,
            long_duration_min=cfg.long_duration_min,
        ) == SIZE_SHORT

    @classmethod
    def from_raw(
        cls,
        raw: Mapping[str, Any],
        index: int,
        *,
        rider: Any | None = None,
        candidate_count: int | None = None,
    ) -> "ReservationOrder":
        """Build an order from a JSON-ish request envelope (a rank payload plus scheduling hints)."""
        if not isinstance(raw, Mapping):
            raise BatchError("INVALID_ORDER", f"order[{index}] must be a JSON object")
        rider_raw = raw.get("rider")
        if not isinstance(rider_raw, Mapping):
            raise BatchError("MISSING_RIDER", f"order[{index}] is missing a rider object")
        candidates = raw.get("candidates")
        if candidate_count is None:
            candidate_count = (
                len(candidates)
                if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes))
                else 0
            )

        rider_id = str(rider_raw.get("rider_id", "")).strip() or f"RIDER-{index:04d}"
        order_id = str(
            raw.get("order_id")
            or raw.get("reservation_id")
            or raw.get("booking_id")
            or rider_id
        ).strip()

        duration_raw = raw.get("duration_min", raw.get("booking_duration_min"))
        duration_min: int | None
        if duration_raw is not None:
            duration_min = int(duration_raw)
        elif rider is not None:
            duration_min = int(rider.preferred_duration_min)
        else:
            duration_min = None

        cost_raw = raw.get("cost_units", raw.get("compute_cost", raw.get("estimated_cost")))
        cost_units = float(cost_raw) if cost_raw is not None else float(max(1, int(candidate_count)))

        group_raw = raw.get("group_key", raw.get("coalesce_group", raw.get("pace_group")))
        if group_raw is None and rider is not None:
            group_raw = rider.target_pace_group
        if group_raw is None:
            group_raw = rider_raw.get("target_pace_group", "default")
        group_key = str(group_raw).strip().lower().replace("-", "_") or "default"

        request_id = str(raw.get("request_id") or order_id)
        payload = dict(raw)
        payload["request_id"] = request_id

        chunk_order = raw.get("chunk_order")
        if chunk_order is not None and not isinstance(chunk_order, (str, bytes)):
            chunk_order = tuple(int(v) for v in chunk_order)
        else:
            chunk_order = None

        size_class = str(raw.get("size_class") or classify_size(cost_units, duration_min))
        metadata = raw.get("metadata")
        return cls(
            order_id=order_id,
            payload=payload,
            arrival_seq=int(raw.get("enqueue_seq", raw.get("arrival_seq", index))),
            arrival_time=float(raw.get("enqueued_at", raw.get("arrival_time", 0.0)) or 0.0),
            group_key=group_key,
            cost_units=cost_units,
            duration_min=duration_min,
            size_class=size_class,
            request_id=request_id,
            chunk_size=(int(raw["chunk_size"]) if raw.get("chunk_size") is not None else None),
            chunk_seed=(int(raw["chunk_seed"]) if raw.get("chunk_seed") is not None else None),
            chunk_order=chunk_order,
            pad_empty=bool(raw.get("pad_empty", False)),
            metadata=dict(metadata) if isinstance(metadata, Mapping) else {},
        )


@dataclass(frozen=True)
class BatchDecision:
    """The system's deterministic decision to coalesce a set of orders into one dispatch batch."""

    batch_id: str
    order_ids: tuple[str, ...]
    dispatch_order: tuple[str, ...]
    group_keys: tuple[str, ...]
    size_classes: tuple[str, ...]
    member_count: int
    cost_units: float
    cross_group: bool
    fast_lane: bool
    strategy: str
    reason_codes: tuple[str, ...]
    rationale: str
    process_wait_cost: dict[str, float]
    response_wait_cost: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "order_ids": list(self.order_ids),
            "dispatch_order": list(self.dispatch_order),
            "group_keys": list(self.group_keys),
            "size_classes": list(self.size_classes),
            "member_count": self.member_count,
            "cost_units": round(self.cost_units, 6),
            "cross_group": self.cross_group,
            "fast_lane": self.fast_lane,
            "strategy": self.strategy,
            "reason_codes": list(self.reason_codes),
            "rationale": self.rationale,
            "process_wait_cost": {k: round(v, 6) for k, v in self.process_wait_cost.items()},
            "response_wait_cost": {k: round(v, 6) for k, v in self.response_wait_cost.items()},
        }


@dataclass(frozen=True)
class BatchPlan:
    """Full coalescing plan: ordered batches plus aggregate fairness/resource statistics."""

    batches: tuple[BatchDecision, ...]
    config: dict[str, Any]
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_count": len(self.batches),
            "config": self.config,
            "stats": self.stats,
            "batches": [batch.to_dict() for batch in self.batches],
        }


@dataclass(frozen=True)
class MemoryReport:
    """Tracemalloc high-water marks proving the streaming executor stays near per-order cost."""

    traced: bool
    planning_peak_bytes: int = 0
    baseline_probe_peak_bytes: int = 0
    max_order_peak_bytes: int = 0
    batch_peak_bytes: int = 0
    ratio: float | None = None
    limit_ratio: float = 2.0
    within_limit: bool | None = None
    rss_max_kb: int | None = None
    order_peak_bytes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "traced": self.traced,
            "planning_peak_bytes": self.planning_peak_bytes,
            "baseline_probe_peak_bytes": self.baseline_probe_peak_bytes,
            "max_order_peak_bytes": self.max_order_peak_bytes,
            "batch_peak_bytes": self.batch_peak_bytes,
            "peak_ratio_vs_single_order": (round(self.ratio, 4) if self.ratio is not None else None),
            "limit_ratio": self.limit_ratio,
            "within_limit": self.within_limit,
            "rss_max_kb": self.rss_max_kb,
            "order_peak_bytes": dict(self.order_peak_bytes),
        }


@dataclass(frozen=True)
class OrderBatchOutcome:
    """Per-order result or isolated failure inside a coalesced batch run."""

    order_id: str
    sequence: int
    ok: bool
    request_id: str | None
    policy_version: int | None
    config_hash: str | None
    result: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    chunking: dict[str, Any] = field(default_factory=dict)
    invariants: dict[str, Any] | None = None
    peak_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "sequence": self.sequence,
            "ok": self.ok,
            "request_id": self.request_id,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "chunking": self.chunking,
            "invariants": self.invariants,
            "peak_bytes": self.peak_bytes,
            "pipeline": self.result,
        }


@dataclass(frozen=True)
class BatchRunReport:
    """Complete coalesced execution report with plan, per-order schedules, memory, and audit refs."""

    run_id: str
    ok: bool
    plan: dict[str, Any]
    orders: tuple[OrderBatchOutcome, ...]
    memory: dict[str, Any]
    journal_entries: tuple[dict[str, Any], ...]
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "run_id": self.run_id,
            "plan": self.plan,
            "memory": self.memory,
            "journal_entries": list(self.journal_entries),
            "stats": self.stats,
            "orders": [order.to_dict() for order in self.orders],
        }
