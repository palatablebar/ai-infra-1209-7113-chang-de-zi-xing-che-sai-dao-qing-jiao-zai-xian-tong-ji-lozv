"""Candidate chunk construction and batch-invariance verification helpers.

The production invariant lives in ``BankSafetyRankerService.score_and_rank_chunked``:
chunk-local per-slot scoring plus canonical-order global calibration.  This module provides
deterministic chunk shaping (out-of-order cuts, empty padding) and a comparator used by the
``fuzz``/``bench`` CLI and the test suite.
"""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

from velodrome_track_rank.bank_safety_ranker import (
    BankSafetyRankerService,
    RankPolicyWeights,
    TrackSlotCandidate,
)
from velodrome_track_rank.pace_welford_norm.contracts import NormalizedTrackFeatures
from velodrome_track_rank.rider_ctx_prep.contracts import RiderContextProfile


def split_into_chunks(
    candidates: Sequence[TrackSlotCandidate],
    chunk_size: int,
) -> list[list[TrackSlotCandidate]]:
    """Cut the canonical candidate list into contiguous chunks."""
    size = max(1, int(chunk_size))
    return [list(candidates[i : i + size]) for i in range(0, len(candidates), size)]


def build_shuffled_padded_chunks(
    candidates: Sequence[TrackSlotCandidate],
    chunk_size: int,
    seed: int,
    *,
    add_empty_chunks: bool = True,
    pad_chunks: bool = True,
) -> list[list[Any]]:
    """Build chunks whose batch order is shuffled, with optional empty/padded slots.

    The returned structure may contain ``None`` padding members and empty chunks; the ranker
    masks both without touching scores.
    """
    rng = random.Random(int(seed))
    chunks: list[list[Any]] = split_into_chunks(candidates, chunk_size)
    rng.shuffle(chunks)

    if pad_chunks and chunks:
        target = max(len(chunk) for chunk in chunks)
        for chunk in chunks:
            while len(chunk) < target:
                chunk.append(None)

    if add_empty_chunks:
        chunks.append([])
        chunks.append([None, None])
        rng.shuffle(chunks)
    return chunks


def permute_chunk_order(chunk_count: int, seed: int) -> list[int]:
    """Return a deterministic permutation of chunk indices."""
    order = list(range(chunk_count))
    random.Random(int(seed)).shuffle(order)
    return order


def _ranked_fingerprint(result: Any) -> dict[str, Any]:
    return {
        "ranked_ids": [slot.slot_id for slot in result.ranked_slots],
        "blocked_ids": [slot.slot_id for slot in result.blocked_slots],
        "logits": {slot.slot_id: slot.raw_logit for slot in result.ranked_slots},
        "probs": {slot.slot_id: slot.calibrated_prob for slot in result.ranked_slots},
        "ood_rejected": result.ood_rejected,
        "free_energy": result.free_energy,
    }


def compare_chunk_variants(
    rider: RiderContextProfile,
    candidates: Sequence[TrackSlotCandidate],
    normalized_features: Mapping[str, NormalizedTrackFeatures],
    weights: RankPolicyWeights,
    config_hash: str,
    *,
    chunk_sizes: Sequence[int] = (1, 2, 3, 5, 8),
    seeds: Sequence[int] = (1, 7, 42),
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Compare the canonical full ranking against shuffled/padded chunked variants.

    Each variant uses a fresh ranker cache so the comparison exercises the chunk assembly
    rather than a cache hit.  Returns per-variant diffs and an overall ``passed`` verdict.
    """
    full = BankSafetyRankerService().score_and_rank(
        rider, candidates, normalized_features, weights, config_hash
    )
    baseline = _ranked_fingerprint(full)

    variant_reports: list[dict[str, Any]] = []
    max_prob_diff = 0.0
    max_logit_diff = 0.0
    order_mismatches = 0

    for chunk_size in chunk_sizes:
        if chunk_size <= 0:
            continue
        for seed in seeds:
            chunks = build_shuffled_padded_chunks(candidates, chunk_size, seed)
            variant = BankSafetyRankerService().score_and_rank_chunked(
                rider,
                candidates,
                normalized_features,
                weights,
                config_hash,
                chunks=chunks,
            )
            fp = _ranked_fingerprint(variant)
            ranked_match = fp["ranked_ids"] == baseline["ranked_ids"]
            blocked_match = fp["blocked_ids"] == baseline["blocked_ids"]
            prob_diff = max(
                (
                    abs(fp["probs"].get(slot_id, 0.0) - baseline["probs"].get(slot_id, 0.0))
                    for slot_id in baseline["probs"]
                ),
                default=0.0,
            )
            logit_diff = max(
                (
                    abs(fp["logits"].get(slot_id, 0.0) - baseline["logits"].get(slot_id, 0.0))
                    for slot_id in baseline["logits"]
                ),
                default=0.0,
            )
            max_prob_diff = max(max_prob_diff, prob_diff)
            max_logit_diff = max(max_logit_diff, logit_diff)
            if not ranked_match:
                order_mismatches += 1
            variant_reports.append(
                {
                    "chunk_size": chunk_size,
                    "seed": seed,
                    "ranked_order_match": ranked_match,
                    "blocked_order_match": blocked_match,
                    "max_prob_diff": prob_diff,
                    "max_logit_diff": logit_diff,
                    "ood_rejected_match": fp["ood_rejected"] == baseline["ood_rejected"],
                }
            )

    passed = (
        order_mismatches == 0
        and max_prob_diff <= tolerance
        and max_logit_diff <= tolerance
        and all(v["blocked_order_match"] and v["ood_rejected_match"] for v in variant_reports)
    )
    return {
        "passed": passed,
        "tolerance": tolerance,
        "variant_count": len(variant_reports),
        "order_mismatches": order_mismatches,
        "max_abs_prob_diff": max_prob_diff,
        "max_abs_logit_diff": max_logit_diff,
        "baseline_ranked_ids": baseline["ranked_ids"],
        "variants": variant_reports,
    }
