"""Sliding-window pace-group diversity mixer with Hamilton largest-remainder quota conservation."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Mapping, Sequence

from velodrome_track_rank.bank_safety_ranker.contracts import RankedTrackSlot

from .contracts import CadenceMixError, CadenceMixPlan, MixedSlotItem


def hamilton_largest_remainder_quotas(
    proportions: Mapping[str, float],
    total_slots: int,
) -> dict[str, int]:
    """Allocate integer group quotas summing strictly to total_slots via largest remainder."""
    if total_slots < 0:
        raise CadenceMixError("NEGATIVE_TOTAL_SLOTS", f"total_slots must be >= 0, got {total_slots}")
    if not proportions:
        raise CadenceMixError("EMPTY_QUOTA_PROPORTIONS", "proportions mapping cannot be empty")
    if total_slots == 0:
        return {group: 0 for group in proportions}

    cleaned: dict[str, Decimal] = {}
    for group, weight in proportions.items():
        w = Decimal(str(weight))
        if w < 0 or not w.is_finite():
            raise CadenceMixError("INVALID_QUOTA_WEIGHT", f"group '{group}' weight {weight!r} invalid")
        cleaned[group] = w

    weight_sum = sum(cleaned.values())
    if weight_sum <= Decimal("0"):
        raise CadenceMixError("ZERO_QUOTA_SUM", "sum of quota weights must be strictly positive")

    target = Decimal(total_slots)
    floors: dict[str, int] = {}
    remainders: list[tuple[Decimal, Decimal, str]] = []
    for group, w in cleaned.items():
        exact = (w / weight_sum) * target
        base = int(exact // Decimal("1"))
        rem = exact - Decimal(base)
        floors[group] = base
        remainders.append((rem, w, group))

    deficit = total_slots - sum(floors.values())
    remainders.sort(key=lambda item: (-item[0], -item[1], item[2]))
    for idx in range(deficit):
        _, _, group = remainders[idx]
        floors[group] += 1

    assert sum(floors.values()) == total_slots
    return floors


def _max_consecutive_run(groups: Sequence[str]) -> int:
    if not groups:
        return 0
    best = 1
    current = 1
    for idx in range(1, len(groups)):
        if groups[idx] == groups[idx - 1]:
            current += 1
            best = max(best, current)
        else:
            current = 1
    return best


class CadenceDiversityMixerService:
    """Balances sprint, pursuit, and endurance slots across sliding windows without quota drift."""

    def mix(
        self,
        ranked_slots: Sequence[RankedTrackSlot],
        pace_quotas: Mapping[str, float],
        top_k: int,
        sliding_window_size: int = 3,
        max_consecutive_same_group: int = 1,
    ) -> CadenceMixPlan:
        """Mix eligible slots into a diversified schedule conserving total quota sum."""
        if top_k < 1:
            raise CadenceMixError("INVALID_TOP_K", f"top_k must be >= 1, got {top_k}")
        if sliding_window_size < 1:
            raise CadenceMixError("INVALID_WINDOW_SIZE", "sliding_window_size must be >= 1")
        if max_consecutive_same_group < 1:
            raise CadenceMixError("INVALID_CONSECUTIVE_CAP", "max_consecutive_same_group must be >= 1")

        eligible = [slot for slot in ranked_slots if slot.safety_eligible]
        effective_k = min(top_k, len(eligible))
        if effective_k == 0:
            zero_quotas = hamilton_largest_remainder_quotas(pace_quotas, 0)
            return CadenceMixPlan(
                requested_k=top_k,
                effective_k=0,
                target_quotas=zero_quotas,
                realized_counts=dict(zero_quotas),
                quota_sum_conserved=True,
                max_consecutive_run=0,
                window_relaxation_count=0,
                shortfall_notes=("NO_ELIGIBLE_CANDIDATES",),
                items=(),
            )

        ordered = sorted(
            eligible,
            key=lambda item: (-item.calibrated_prob, -item.raw_logit, item.slot_id),
        )
        by_group: dict[str, list[RankedTrackSlot]] = {group: [] for group in pace_quotas}
        overflow_groups: list[RankedTrackSlot] = []
        for slot in ordered:
            if slot.pace_group in by_group:
                by_group[slot.pace_group].append(slot)
            else:
                overflow_groups.append(slot)

        base_quotas = hamilton_largest_remainder_quotas(pace_quotas, effective_k)
        target_quotas, shortfall_notes = self._reconcile_supply_capacities(
            base_quotas=base_quotas,
            by_group=by_group,
            effective_k=effective_k,
            proportions=pace_quotas,
        )

        remaining_quota = dict(target_quotas)
        cursors: dict[str, int] = {group: 0 for group in by_group}
        chosen_groups: list[str] = []
        selected: list[MixedSlotItem] = []
        relaxations = 0

        for pos in range(1, effective_k + 1):
            recent_window = chosen_groups[-(sliding_window_size - 1) :] if sliding_window_size > 1 else []
            strict_candidates: list[tuple[float, RankedTrackSlot]] = []
            relaxed_candidates: list[tuple[float, RankedTrackSlot]] = []

            for group, quota_left in remaining_quota.items():
                if quota_left <= 0:
                    continue
                idx = cursors[group]
                pool = by_group[group]
                if idx >= len(pool):
                    continue
                cand = pool[idx]
                same_in_window = sum(1 for g in recent_window if g == group)
                consecutive_tail = 0
                for prev_g in reversed(chosen_groups):
                    if prev_g == group:
                        consecutive_tail += 1
                    else:
                        break
                # Penalize slight repetition softly while enforcing hard window cap when feasible
                adj_score = cand.calibrated_prob - 0.015 * same_in_window
                if consecutive_tail < max_consecutive_same_group and same_in_window < max_consecutive_same_group:
                    strict_candidates.append((adj_score, cand))
                else:
                    relaxed_candidates.append((adj_score, cand))

            used_relaxed = False
            if strict_candidates:
                strict_candidates.sort(key=lambda pair: (-pair[0], -pair[1].raw_logit, pair[1].slot_id))
                best_adj, chosen = strict_candidates[0]
            elif relaxed_candidates:
                relaxed_candidates.sort(key=lambda pair: (-pair[0], -pair[1].raw_logit, pair[1].slot_id))
                best_adj, chosen = relaxed_candidates[0]
                used_relaxed = True
                relaxations += 1
            else:
                break

            cursors[chosen.pace_group] += 1
            remaining_quota[chosen.pace_group] -= 1
            chosen_groups.append(chosen.pace_group)
            selected.append(
                MixedSlotItem(
                    rank_pos=pos,
                    slot_id=chosen.slot_id,
                    pace_group=chosen.pace_group,
                    zone=chosen.zone,
                    start_min=chosen.start_min,
                    end_min=chosen.end_min,
                    lead_hours=chosen.lead_hours,
                    raw_logit=chosen.raw_logit,
                    calibrated_prob=chosen.calibrated_prob,
                    diversity_adjusted_score=best_adj,
                    relaxed_window_constraint=used_relaxed,
                )
            )

        if len(selected) < effective_k and overflow_groups:
            for extra in overflow_groups:
                if len(selected) >= effective_k:
                    break
                chosen_groups.append(extra.pace_group)
                selected.append(
                    MixedSlotItem(
                        rank_pos=len(selected) + 1,
                        slot_id=extra.slot_id,
                        pace_group=extra.pace_group,
                        zone=extra.zone,
                        start_min=extra.start_min,
                        end_min=extra.end_min,
                        lead_hours=extra.lead_hours,
                        raw_logit=extra.raw_logit,
                        calibrated_prob=extra.calibrated_prob,
                        diversity_adjusted_score=extra.calibrated_prob,
                        relaxed_window_constraint=True,
                    )
                )

        realized = {group: 0 for group in pace_quotas}
        for item in selected:
            realized[item.pace_group] = realized.get(item.pace_group, 0) + 1

        conserved = (sum(realized.values()) == len(selected)) and (sum(target_quotas.values()) == effective_k)
        return CadenceMixPlan(
            requested_k=top_k,
            effective_k=len(selected),
            target_quotas=target_quotas,
            realized_counts=realized,
            quota_sum_conserved=conserved,
            max_consecutive_run=_max_consecutive_run(chosen_groups),
            window_relaxation_count=relaxations,
            shortfall_notes=shortfall_notes,
            items=tuple(selected),
        )

    def _reconcile_supply_capacities(
        self,
        base_quotas: Mapping[str, int],
        by_group: Mapping[str, Sequence[RankedTrackSlot]],
        effective_k: int,
        proportions: Mapping[str, float],
    ) -> tuple[dict[str, int], tuple[str, ...]]:
        adjusted = dict(base_quotas)
        notes: list[str] = []
        deficit = 0
        for group, quota in list(adjusted.items()):
            supply = len(by_group.get(group, ()))
            if supply < quota:
                short = quota - supply
                adjusted[group] = supply
                deficit += short
                notes.append(f"SUPPLY_SHORTFALL:{group}:{supply}<{quota}")

        while deficit > 0:
            receivers = [
                g for g in adjusted
                if len(by_group.get(g, ())) > adjusted[g]
            ]
            if not receivers:
                break
            receivers.sort(key=lambda g: (-float(proportions.get(g, 0.0)), g))
            for g in receivers:
                if deficit == 0:
                    break
                if len(by_group[g]) > adjusted[g]:
                    adjusted[g] += 1
                    deficit -= 1

        if sum(adjusted.values()) != effective_k:
            notes.append(f"TOTAL_CAPACITY_BOUND:{sum(adjusted.values())}!={effective_k}")
        return adjusted, tuple(notes)
