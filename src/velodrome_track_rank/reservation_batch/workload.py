"""Deterministic synthetic evening-peak workloads for CLI run/bench/fuzz and tests."""

from __future__ import annotations

import random
from typing import Any, Sequence

PACE_GROUPS: tuple[str, ...] = ("sprint", "pursuit", "endurance")
GROUP_ZONE: dict[str, str] = {
    "sprint": "sprinter_lane",
    "pursuit": "stayer_line",
    "endurance": "blue_band",
}
BIKE_BY_GROUP: dict[str, tuple[str, ...]] = {
    "sprint": ("sprint_carbon", "keirin_steel", "track_fixed"),
    "pursuit": ("pursuit_aero", "track_fixed"),
    "endurance": ("track_fixed", "pursuit_aero"),
}
FITNESS_TIERS: tuple[str, ...] = ("elite", "competitive", "club", "novice")


def generate_slot_pool(rng: random.Random, size: int = 48) -> list[dict[str, Any]]:
    """Generate a reusable pool of well-formed track candidate slots."""
    pool: list[dict[str, Any]] = []
    for i in range(size):
        group = PACE_GROUPS[i % len(PACE_GROUPS)]
        duration = 30 if i % 2 == 0 else 60
        start = 420 + ((i * 37) % 900)  # spread across 07:00..22:00
        start = min(start, 1440 - duration - 1)
        end = start + duration
        pool.append(
            {
                "slot_id": f"POOL-{i:03d}-{group[:2].upper()}",
                "pace_group": group,
                "zone": GROUP_ZONE[group],
                "start_min": int(start),
                "end_min": int(end),
                "bank_angle_deg": round(rng.uniform(38.0, 46.5), 1),
                "track_humidity_pct": round(rng.uniform(43.0, 52.0), 1),
                "bank_friction_mu": round(rng.uniform(0.54, 0.67), 2),
                "lane_speed_kph": round(rng.uniform(47.0, 65.0), 1),
                "plank_wear_idx": round(rng.uniform(0.10, 0.26), 2),
                "air_density_kgm3": round(rng.uniform(1.16, 1.22), 2),
                "lead_hours": rng.choice([0.5, 1.0, 2.0, 4.0, 8.0]),
                "base_logit_bias": round(rng.uniform(-0.35, 0.65), 3),
            }
        )
    return pool


def _make_rider(rng: random.Random, index: int, group: str, duration_min: int) -> dict[str, Any]:
    start = rng.randint(480, max(481, 1440 - duration_min - 30))
    end = min(1440, start + duration_min)
    return {
        "rider_id": f"PEAK-RIDER-{index:03d}",
        "bike_type": rng.choice(BIKE_BY_GROUP[group]),
        "max_bank_deg": round(rng.uniform(41.0, 50.0), 1),
        "target_pace_group": group,
        "preferred_start_min": int(start),
        "preferred_end_min": int(end),
        "fitness_tier": rng.choice(FITNESS_TIERS),
        "tire_width_mm": round(rng.uniform(19.0, 27.0), 1),
        "tire_pressure_psi": round(rng.uniform(100.0, 195.0), 1),
        "top_k": rng.choice([4, 5, 6, 8]),
    }


def generate_peak_orders(
    n_orders: int = 12,
    seed: int = 20261209,
    *,
    pool: Sequence[dict[str, Any]] | None = None,
    force_chunking: bool | None = None,
) -> list[dict[str, Any]]:
    """Generate mixed short/medium/long reservation orders with optional chunking hints."""
    rng = random.Random(seed)
    slot_pool = list(pool) if pool is not None else generate_slot_pool(rng)
    orders: list[dict[str, Any]] = []

    for i in range(n_orders):
        pattern = i % 4
        if pattern == 0:
            size_class = "short"
            n_candidates = rng.randint(2, 4)
            duration_min = rng.choice([30, 45, 60])
        elif pattern == 2:
            size_class = "long"
            n_candidates = rng.randint(10, 18)
            duration_min = rng.choice([180, 240, 300, 360])
        else:
            size_class = "medium"
            n_candidates = rng.randint(5, 9)
            duration_min = rng.choice([90, 120, 150])

        group = PACE_GROUPS[i % 3]
        candidates = rng.sample(slot_pool, min(n_candidates, len(slot_pool)))
        chunk_size = None
        if force_chunking is True or (force_chunking is None and rng.random() < 0.75):
            chunk_size = rng.choice([2, 3, 4, 5, 6])

        order: dict[str, Any] = {
            "order_id": f"PEAK-ORDER-{i + 1:03d}",
            "rider": _make_rider(rng, i + 1, group, duration_min),
            "candidates": candidates,
            "duration_min": duration_min,
            "size_class": size_class,
            "group_key": group,
            "enqueue_seq": i,
            "enqueued_at": round(i * rng.uniform(0.4, 1.6), 3),
            "cost_units": float(len(candidates)),
            "pad_empty": bool(chunk_size),
        }
        if chunk_size is not None:
            order["chunk_size"] = chunk_size
            order["chunk_seed"] = seed * 1000 + i
        orders.append(order)
    return orders


def build_peak_batch_request(
    n_orders: int = 12,
    seed: int = 20261209,
    *,
    planner: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build a complete ``POST /api/track/reservations/batch`` request body."""
    return {
        "run_id": run_id or f"peak-{seed}-{n_orders}",
        "orders": generate_peak_orders(n_orders=n_orders, seed=seed),
        "planner": planner or {
            "max_batch_orders": 4,
            "max_batch_cost_units": 16.0,
            "cross_group_coalesce": True,
            "max_short_response_wait_cost": 12.0,
            "short_first_within_batch": True,
        },
        "memory": {"limit_ratio": 2.0},
        "verify_invariance": False,
    }


def generate_fuzz_order(rng: random.Random, index: int) -> dict[str, Any]:
    """Generate one arbitrary but domain-valid order for adversarial fuzzing."""
    pool = generate_slot_pool(rng, rng.randint(12, 40))
    n_candidates = rng.randint(1, min(25, len(pool)))
    group = rng.choice(PACE_GROUPS)
    duration_min = rng.choice([30, 45, 60, 90, 120, 180, 240, 360])
    candidates = rng.sample(pool, n_candidates)
    order = {
        "order_id": f"FUZZ-ORDER-{index:04d}",
        "rider": _make_rider(rng, 10_000 + index, group, duration_min),
        "candidates": candidates,
        "duration_min": duration_min,
        "enqueue_seq": index,
        "group_key": group,
        "cost_units": float(n_candidates),
        "chunk_size": rng.choice([None, 1, 2, 3, 4, 5, 8]),
        "chunk_seed": rng.randint(0, 10**6),
        "pad_empty": rng.choice([True, False]),
    }
    return order
