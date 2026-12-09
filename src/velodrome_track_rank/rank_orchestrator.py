"""Top-level pipeline orchestrator wiring all eight velodrome ranking subpackages."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from velodrome_track_rank.bank_safety_ranker import (
    BankRankingError,
    BankSafetyRankerService,
    RankPolicyWeights,
    TrackSlotCandidate,
)
from velodrome_track_rank.cadence_div_mixer import (
    CadenceDiversityMixerService,
    CadenceMixError,
)
from velodrome_track_rank.pace_rank_eval import (
    PaceRankEvalService,
    RankEvalError,
)
from velodrome_track_rank.pace_welford_norm import (
    TelemetrySample,
    TelemetryValidationError,
    TrackWelfordNormalizer,
)
from velodrome_track_rank.plank_maint_rerank import (
    BatchRerankItem,
    MaintFilterError,
    PlankMaintRerankService,
)
from velodrome_track_rank.rider_ctx_prep import (
    RiderContextPrepService,
    RiderPrepValidationError,
)
from velodrome_track_rank.track_policy_vault import (
    PolicyBroadcastSummary,
    PolicySnapshot,
    PolicyValidationError,
    TrackPolicyVaultService,
)
from velodrome_track_rank.velodrome_journal import VelodromeJournalService
from velodrome_track_rank.velodrome_wal_db import StalePolicyCommitError, VelodromeWalDb
from velodrome_track_rank.reservation_batch import (
    BatchError as ReservationBatchError,
    ReservationBatchCoordinator,
)


class OrchestratorRequestError(ValueError):
    """Raised when an end-to-end API or CLI request fails domain or schema validation."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        self.code = code
        self.status_code = status_code
        super().__init__(f"[{code}] {message}")


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class VelodromeRankOrchestrator:
    """Coordinates rider prep, Welford norm, safety ranking, diversity mixing, maint rerank, and audit."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        root = _default_project_root()
        resolved_db = Path(
            db_path or os.environ.get("VELODROME_DB_PATH", "/tmp/velodrome_track_rank.sqlite3")
        )
        resolved_policy = Path(
            policy_path or os.environ.get("VELODROME_POLICY_PATH", root / "configs/velodrome_rank_policy.json")
        )
        resolved_seed = Path(
            seed_path or os.environ.get("VELODROME_SEED_PATH", root / "configs/track_slot_seed.json")
        )

        self.db = VelodromeWalDb(resolved_db)
        self.rider_prep = RiderContextPrepService()
        self.ranker = BankSafetyRankerService()
        self.mixer = CadenceDiversityMixerService()
        self.reranker = PlankMaintRerankService()
        self.journal = VelodromeJournalService(self.db)
        self.vault = TrackPolicyVaultService(
            db=self.db,
            seed_policy_path=resolved_policy,
            ranker_service=self.ranker,
            rerank_service=self.reranker,
            journal_service=self.journal,
        )
        self.evaluator = PaceRankEvalService()
        self._batch_coordinator: ReservationBatchCoordinator | None = None

        self.seed_data = self._load_seed(resolved_seed)
        active = self.vault.get_active_policy()
        self.normalizer = TrackWelfordNormalizer(
            eps=float(active.policy.get("welford_eps", 1e-8)),
        )
        ref_samples = self.seed_data.get("reference_telemetry", [])
        if ref_samples:
            self.normalizer.fit(ref_samples)

    @staticmethod
    def _load_seed(seed_path: Path) -> dict[str, Any]:
        if not seed_path.is_file():
            return {"reference_telemetry": [], "default_maint_windows": []}
        return json.loads(seed_path.read_text(encoding="utf-8"))

    def rank_pipeline(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run full ranking pipeline: prep -> Welford -> ranker -> diversity -> maint -> journal."""
        return self._execute_rank_pipeline(payload)

    def rank_pipeline_chunked(
        self,
        payload: Mapping[str, Any],
        *,
        candidate_chunk_size: int | None = None,
        candidate_chunk_seed: int | None = None,
        candidate_chunk_order: Sequence[int] | None = None,
        pad_empty_chunks: bool = False,
        maint_windows_override: Sequence[Mapping[str, Any]] | None = None,
        append_journal: bool = True,
    ) -> dict[str, Any]:
        """Run the same pipeline with order-independent chunked candidate safety scoring.

        Chunk boundaries, shuffled chunk order, and empty padding slots cannot change the
        safety scores, diversity order, or final schedule relative to a full per-order run.
        """
        return self._execute_rank_pipeline(
            payload,
            candidate_chunk_size=candidate_chunk_size,
            candidate_chunk_seed=candidate_chunk_seed,
            candidate_chunk_order=candidate_chunk_order,
            pad_empty_chunks=pad_empty_chunks,
            maint_windows_override=maint_windows_override,
            append_journal=append_journal,
        )

    def _execute_rank_pipeline(
        self,
        payload: Mapping[str, Any],
        *,
        candidate_chunk_size: int | None = None,
        candidate_chunk_seed: int | None = None,
        candidate_chunk_order: Sequence[int] | None = None,
        pad_empty_chunks: bool = False,
        maint_windows_override: Sequence[Mapping[str, Any]] | None = None,
        append_journal: bool = True,
    ) -> dict[str, Any]:
        """Shared pipeline core used by single-order and coalesced batch execution."""
        if not isinstance(payload, Mapping):
            raise OrchestratorRequestError("INVALID_JSON_OBJECT", "request body must be a JSON object")

        rider_raw = payload.get("rider")
        if not isinstance(rider_raw, Mapping):
            raise OrchestratorRequestError("MISSING_RIDER", "rider object is required")
        candidates_raw = payload.get("candidates")
        if not isinstance(candidates_raw, Sequence) or isinstance(candidates_raw, (str, bytes)) or not candidates_raw:
            raise OrchestratorRequestError("MISSING_CANDIDATES", "non-empty candidates list is required")

        if maint_windows_override is not None:
            maint_raw = maint_windows_override
        else:
            maint_raw = payload.get("maint_windows")
            if maint_raw is None:
                maint_raw = self.seed_data.get("default_maint_windows", [])
        if not isinstance(maint_raw, Sequence) or isinstance(maint_raw, (str, bytes)):
            raise OrchestratorRequestError("INVALID_MAINT_WINDOWS", "maint_windows must be a list")

        try:
            rider = self.rider_prep.parse_raw_payload(rider_raw)
            candidates = [TrackSlotCandidate.from_mapping(item) for item in candidates_raw]
            active = self.vault.get_active_policy()
            weights = RankPolicyWeights.from_policy_dict(active.policy)
            if "temperature" in payload:
                weights = RankPolicyWeights(
                    temperature=float(payload["temperature"]),
                    max_free_energy=weights.max_free_energy,
                    min_rubber_grip_mu=weights.min_rubber_grip_mu,
                    max_z_magnitude=weights.max_z_magnitude,
                    grip_z=weights.grip_z,
                    humidity_z=weights.humidity_z,
                    speed_z=weights.speed_z,
                    wear_z=weights.wear_z,
                    bank_margin=weights.bank_margin,
                    pace_match=weights.pace_match,
                )

            norm = TrackWelfordNormalizer(eps=float(active.policy.get("welford_eps", 1e-8)))
            ref_samples = self.seed_data.get("reference_telemetry", [])
            if ref_samples:
                norm.fit(ref_samples)
            else:
                norm.fit([
                    TelemetrySample(
                        slot_id=c.slot_id,
                        track_humidity_pct=c.track_humidity_pct,
                        bank_friction_mu=c.bank_friction_mu,
                        lane_speed_kph=c.lane_speed_kph,
                        plank_wear_idx=c.plank_wear_idx,
                        air_density_kgm3=c.air_density_kgm3,
                    )
                    for c in candidates
                ])

            norm_map = {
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

            if candidate_chunk_size is not None or candidate_chunk_order is not None:
                rank_res = self.ranker.score_and_rank_chunked(
                    rider=rider,
                    candidates=candidates,
                    normalized_features=norm_map,
                    weights=weights,
                    config_hash=active.config_hash,
                    chunk_size=candidate_chunk_size,
                    chunk_seed=candidate_chunk_seed,
                    chunk_order=candidate_chunk_order,
                    pad_empty=pad_empty_chunks,
                )
            else:
                rank_res = self.ranker.score_and_rank(
                    rider=rider,
                    candidates=candidates,
                    normalized_features=norm_map,
                    weights=weights,
                    config_hash=active.config_hash,
                )

            top_k = int(payload.get("top_k", rider.top_k))
            mix_plan = self.mixer.mix(
                ranked_slots=rank_res.ranked_slots,
                pace_quotas=active.policy["pace_quotas"],
                top_k=top_k,
                sliding_window_size=int(active.policy.get("sliding_window_size", 3)),
                max_consecutive_same_group=int(active.policy.get("max_consecutive_same_group", 1)),
            )

            req_id = str(payload.get("request_id") or f"req-{uuid.uuid4().hex[:12]}")
            rerank_res = self.reranker.rerank_mixed_slots(
                request_id=req_id,
                mixed_items=mix_plan.items,
                maint_windows=maint_raw,
                decay_lambda=float(active.policy.get("proximity_decay_lambda", 0.08)),
                config_hash=active.config_hash,
                maint_buffer_minutes=int(active.policy.get("maint_buffer_minutes", 0)),
            )

            journal_entry = None
            if append_journal:
                journal_entry = self.journal.append_decision(
                    entry_id=req_id,
                    config_hash=active.config_hash,
                    payload={
                        "rider_id": rider.rider_id,
                        "policy_version": active.version,
                        "ood_rejected": rank_res.ood_rejected,
                        "free_energy": round(rank_res.free_energy, 6),
                        "kept_slot_ids": [s.slot_id for s in rerank_res.kept_slots],
                        "excluded_count": len(rerank_res.excluded_slots),
                    },
                )
        except (
            RiderPrepValidationError,
            TelemetryValidationError,
            BankRankingError,
            CadenceMixError,
            MaintFilterError,
            PolicyValidationError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            code = getattr(exc, "code", "INVALID_RANK_REQUEST")
            raise OrchestratorRequestError(code, str(exc), status_code=400) from exc

        return {
            "ok": True,
            "request_id": req_id,
            "policy_version": active.version,
            "config_hash": active.config_hash,
            "rider": rider.to_dict(),
            "ranking": rank_res.to_dict(),
            "diversity_mix": mix_plan.to_dict(),
            "maint_rerank": rerank_res.to_dict(),
            "journal_entry": (
                {
                    "seq": journal_entry.seq,
                    "entry_hash": journal_entry.entry_hash,
                    "prev_hash": journal_entry.prev_hash,
                }
                if journal_entry is not None
                else None
            ),
        }

    def run_reservation_batch(self, payload: Mapping[str, Any] | Sequence[Any]) -> dict[str, Any]:
        """Coalesce a peak-hour batch of reservation orders with per-order invariant schedules."""
        try:
            if self._batch_coordinator is None:
                self._batch_coordinator = ReservationBatchCoordinator(orchestrator=self)
            return self._batch_coordinator.run_request(payload)
        except ReservationBatchError as exc:
            raise OrchestratorRequestError(
                exc.code, exc.raw_message, status_code=exc.status_code
            ) from exc

    def diversify_only(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run standalone sliding-window diversity mixing over pre-scored candidate slots."""
        if not isinstance(payload, Mapping):
            raise OrchestratorRequestError("INVALID_JSON_OBJECT", "request body must be a JSON object")
        raw_slots = payload.get("ranked_slots")
        if not isinstance(raw_slots, Sequence) or isinstance(raw_slots, (str, bytes)):
            raise OrchestratorRequestError("MISSING_RANKED_SLOTS", "ranked_slots list is required")

        active = self.vault.get_active_policy()
        quotas = payload.get("pace_quotas", active.policy["pace_quotas"])
        top_k = int(payload.get("top_k", 6))
        win_size = int(payload.get("sliding_window_size", active.policy.get("sliding_window_size", 3)))
        max_consec = int(payload.get("max_consecutive_same_group", active.policy.get("max_consecutive_same_group", 1)))

        from velodrome_track_rank.bank_safety_ranker import RankedTrackSlot

        try:
            slots = [
                RankedTrackSlot(
                    slot_id=str(item["slot_id"]),
                    pace_group=str(item["pace_group"]).lower(),
                    zone=str(item.get("zone", "blue_band")).lower(),
                    start_min=int(item.get("start_min", 600)),
                    end_min=int(item.get("end_min", 660)),
                    bank_angle_deg=float(item.get("bank_angle_deg", 42.0)),
                    lead_hours=float(item.get("lead_hours", 1.0)),
                    raw_logit=float(item.get("raw_logit", 1.0)),
                    calibrated_prob=float(item["calibrated_prob"]),
                    safety_eligible=bool(item.get("safety_eligible", True)),
                )
                for item in raw_slots
            ]
            plan = self.mixer.mix(
                ranked_slots=slots,
                pace_quotas=quotas,
                top_k=top_k,
                sliding_window_size=win_size,
                max_consecutive_same_group=max_consec,
            )
        except (CadenceMixError, KeyError, TypeError, ValueError) as exc:
            raise OrchestratorRequestError(getattr(exc, "code", "INVALID_DIVERSIFY_REQUEST"), str(exc), 400) from exc

        return {"ok": True, "config_hash": active.config_hash, "diversity_mix": plan.to_dict()}

    def maint_filter_only(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run standalone half-open maintenance exclusion and decay reranking."""
        if not isinstance(payload, Mapping):
            raise OrchestratorRequestError("INVALID_JSON_OBJECT", "request body must be a JSON object")
        raw_items = payload.get("items")
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
            raise OrchestratorRequestError("MISSING_ITEMS", "items list is required")
        maint_raw = payload.get("maint_windows", self.seed_data.get("default_maint_windows", []))
        active = self.vault.get_active_policy()
        decay_lambda = float(payload.get("decay_lambda", active.policy.get("proximity_decay_lambda", 0.08)))
        buffer_min = int(payload.get("maint_buffer_minutes", active.policy.get("maint_buffer_minutes", 0)))
        req_id = str(payload.get("request_id") or f"maint-{uuid.uuid4().hex[:10]}")

        try:
            items = [
                BatchRerankItem(
                    slot_id=str(it["slot_id"]),
                    pace_group=str(it.get("pace_group", "sprint")).lower(),
                    zone=str(it.get("zone", "all")).lower(),
                    start_min=int(it["start_min"]),
                    end_min=int(it["end_min"]),
                    lead_hours=float(it.get("lead_hours", 1.0)),
                    base_score=float(it["base_score"]),
                    valid_mask=bool(it.get("valid_mask", True)),
                )
                for it in raw_items
            ]
            res = self.reranker.rerank_single(
                request_id=req_id,
                items=items,
                maint_windows=maint_raw,
                decay_lambda=decay_lambda,
                config_hash=active.config_hash,
                maint_buffer_minutes=buffer_min,
            )
        except (MaintFilterError, KeyError, TypeError, ValueError) as exc:
            raise OrchestratorRequestError(getattr(exc, "code", "INVALID_MAINT_REQUEST"), str(exc), 400) from exc

        return {"ok": True, "maint_rerank": res.to_dict()}

    def get_policy_state(self) -> dict[str, Any]:
        """Return active policy snapshot, recent version history, and cache invalidation metrics."""
        active: PolicySnapshot = self.vault.get_active_policy()
        return {
            "ok": True,
            "active_policy": active.to_dict(),
            "history": self.vault.list_history(limit=10),
            "downstream_caches": {
                "bank_safety_ranker": {
                    "active_config_hash": self.ranker.cache.active_config_hash,
                    "invalidation_count": self.ranker.cache.invalidation_count,
                    "entries": self.ranker.cache.size(),
                },
                "plank_maint_rerank": {
                    "active_config_hash": self.reranker.cache.active_config_hash,
                    "invalidation_count": self.reranker.cache.invalidation_count,
                    "entries": self.reranker.cache.size(),
                },
                "velodrome_journal": {
                    "active_config_hash": self.journal.cache.active_config_hash,
                    "invalidation_count": self.journal.cache.invalidation_count,
                },
            },
        }

    def publish_policy(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Publish new policy generation with optimistic version lock."""
        if not isinstance(payload, Mapping):
            raise OrchestratorRequestError("INVALID_JSON_OBJECT", "request body must be a JSON object")
        if "expected_version" not in payload or "policy" not in payload:
            raise OrchestratorRequestError("MISSING_POLICY_FIELDS", "expected_version and policy are required")
        try:
            expected_version = int(payload["expected_version"])
            summary: PolicyBroadcastSummary = self.vault.publish_policy(
                new_policy=payload["policy"],
                expected_version=expected_version,
                author=str(payload.get("author", "api_operator")),
                reason=str(payload.get("reason", "api_publish")),
            )
        except StalePolicyCommitError as exc:
            raise OrchestratorRequestError("STALE_POLICY_VERSION", str(exc), status_code=409) from exc
        except (PolicyValidationError, TypeError, ValueError) as exc:
            raise OrchestratorRequestError(getattr(exc, "code", "INVALID_POLICY"), str(exc), 400) from exc
        return {"ok": True, "transition": summary.to_dict()}

    def rollback_policy(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Rollback policy to historical version with optimistic version lock."""
        if not isinstance(payload, Mapping):
            raise OrchestratorRequestError("INVALID_JSON_OBJECT", "request body must be a JSON object")
        if "target_version" not in payload or "expected_version" not in payload:
            raise OrchestratorRequestError(
                "MISSING_ROLLBACK_FIELDS",
                "target_version and expected_version are required",
            )
        try:
            summary = self.vault.rollback_policy(
                target_version=int(payload["target_version"]),
                expected_version=int(payload["expected_version"]),
                author=str(payload.get("author", "api_operator")),
                reason=str(payload.get("reason", "api_rollback")),
            )
        except StalePolicyCommitError as exc:
            raise OrchestratorRequestError("STALE_POLICY_VERSION", str(exc), status_code=409) from exc
        except (PolicyValidationError, TypeError, ValueError) as exc:
            raise OrchestratorRequestError(getattr(exc, "code", "INVALID_ROLLBACK"), str(exc), 400) from exc
        return {"ok": True, "transition": summary.to_dict()}

    def evaluate_cases(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Evaluate ranking test cases via pace_rank_eval."""
        if not isinstance(payload, Mapping) or not isinstance(payload.get("cases"), Sequence):
            raise OrchestratorRequestError("MISSING_EVAL_CASES", "cases list is required")
        try:
            report = self.evaluator.evaluate_suite(payload["cases"])
        except (RankEvalError, TypeError, ValueError) as exc:
            raise OrchestratorRequestError(getattr(exc, "code", "INVALID_EVAL_CASE"), str(exc), 400) from exc
        return {"ok": True, "eval_report": report.to_dict()}

    def get_journal_chain(self) -> dict[str, Any]:
        """Verify and return the full SHA-256 hash-chained decision journal."""
        active = self.vault.get_active_policy()
        report = self.journal.verify_chain(expected_config_hash=active.config_hash)
        return {"ok": report.valid, "journal_chain": report.to_dict()}
