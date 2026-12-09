"""SQLite WAL BEGIN IMMEDIATE optimistic-locked policy vault with downstream cache broadcast."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from velodrome_track_rank.bank_safety_ranker.service import BankSafetyRankerService
from velodrome_track_rank.plank_maint_rerank.contracts import MaintWindow
from velodrome_track_rank.plank_maint_rerank.service import PlankMaintRerankService
from velodrome_track_rank.velodrome_journal.service import VelodromeJournalService
from velodrome_track_rank.velodrome_wal_db import (
    StalePolicyCommitError,
    VelodromeWalDb,
    compute_canonical_hash,
)

from .contracts import (
    PolicyBroadcastSummary,
    PolicySnapshot,
    PolicyValidationError,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TrackPolicyVaultService:
    """Manages versioned ranking & maintenance policies with BEGIN IMMEDIATE optimistic locking."""

    def __init__(
        self,
        db: VelodromeWalDb,
        seed_policy_path: str | Path | None = None,
        ranker_service: BankSafetyRankerService | None = None,
        rerank_service: PlankMaintRerankService | None = None,
        journal_service: VelodromeJournalService | None = None,
    ) -> None:
        self.db = db
        self._subscribers: dict[str, Callable[[str], int]] = {}
        if ranker_service is not None:
            self.register_downstream_invalidation("bank_safety_ranker", ranker_service.invalidate_cache)
        if rerank_service is not None:
            self.register_downstream_invalidation("plank_maint_rerank", rerank_service.invalidate_cache)
        if journal_service is not None:
            self.register_downstream_invalidation("velodrome_journal", journal_service.invalidate_cache)

        if seed_policy_path is not None:
            self.ensure_bootstrapped_from_file(seed_policy_path)

    def register_downstream_invalidation(
        self,
        module_name: str,
        callback: Callable[[str], int],
    ) -> None:
        """Register a downstream module invalidation callback invoked on config_hash change."""
        self._subscribers[module_name] = callback

    def ensure_bootstrapped_from_file(self, policy_path: str | Path) -> PolicySnapshot:
        """Seed version 1 from JSON policy file if the vault has no active version yet."""
        path = Path(policy_path)
        raw_policy = json.loads(path.read_text(encoding="utf-8"))
        return self.ensure_bootstrapped(raw_policy)

    def ensure_bootstrapped(self, initial_policy: Mapping[str, Any]) -> PolicySnapshot:
        """Idempotently initialize version 1 inside BEGIN IMMEDIATE if vault is empty."""
        normalized = self.validate_policy(initial_policy)
        cfg_hash = compute_canonical_hash(normalized)
        policy_json = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        now = _utc_now_iso()

        with self.db.immediate_tx() as conn:
            active_row = conn.execute(
                "SELECT active_version FROM policy_active_pointer WHERE singleton_id = 1"
            ).fetchone()
            if active_row is None:
                conn.execute(
                    """
                    INSERT INTO policy_versions (
                        version, config_hash, policy_json, author, reason, created_at, source_action, parent_version
                    ) VALUES (1, ?, ?, 'system_bootstrap', 'initial seed policy', ?, 'bootstrap', NULL)
                    """,
                    (cfg_hash, policy_json, now),
                )
                conn.execute(
                    """
                    INSERT INTO policy_active_pointer (singleton_id, active_version, config_hash, updated_at)
                    VALUES (1, 1, ?, ?)
                    """,
                    (cfg_hash, now),
                )
                conn.execute(
                    """
                    INSERT INTO policy_audit_log (
                        action, expected_version, resulting_version, config_hash, actor, outcome, detail, recorded_at
                    ) VALUES ('bootstrap', NULL, 1, ?, 'system_bootstrap', 'COMMITTED', 'initial vault seed', ?)
                    """,
                    (cfg_hash, now),
                )
        snap = self.get_active_policy()
        self._broadcast_config_hash(snap.config_hash)
        return snap

    def validate_policy(self, raw_policy: Mapping[str, Any]) -> dict[str, Any]:
        """Validate ranking temperature, free-energy threshold, quotas, and maintenance parameters."""
        if not isinstance(raw_policy, Mapping):
            raise PolicyValidationError("INVALID_POLICY_TYPE", "policy must be a JSON object")

        policy = json.loads(json.dumps(dict(raw_policy)))
        temp = float(policy.get("temperature", 1.35))
        if not math.isfinite(temp) or temp <= 0.0 or temp > 20.0:
            raise PolicyValidationError("INVALID_TEMPERATURE", f"temperature={temp} must lie in (0, 20]")

        max_fe = float(policy.get("max_free_energy", -0.25))
        if not math.isfinite(max_fe):
            raise PolicyValidationError("INVALID_FREE_ENERGY", "max_free_energy must be finite")

        eps = float(policy.get("welford_eps", 1e-8))
        if not math.isfinite(eps) or eps <= 0.0:
            raise PolicyValidationError("INVALID_WELFORD_EPS", "welford_eps must be > 0")

        quotas = policy.get("pace_quotas")
        if not isinstance(quotas, Mapping) or not quotas:
            raise PolicyValidationError("INVALID_PACE_QUOTAS", "pace_quotas must be a non-empty mapping")
        total_q = 0.0
        for grp, weight in quotas.items():
            w = float(weight)
            if not math.isfinite(w) or w < 0.0:
                raise PolicyValidationError("INVALID_QUOTA_WEIGHT", f"quota '{grp}' must be >= 0")
            total_q += w
        if total_q <= 0.0:
            raise PolicyValidationError("ZERO_QUOTA_SUM", "pace_quotas sum must be positive")

        win_size = int(policy.get("sliding_window_size", 3))
        max_consec = int(policy.get("max_consecutive_same_group", 1))
        if win_size < 1 or max_consec < 1:
            raise PolicyValidationError("INVALID_WINDOW_CONFIG", "sliding_window_size and max_consecutive_same_group >= 1")

        decay_lambda = float(policy.get("proximity_decay_lambda", 0.08))
        if not math.isfinite(decay_lambda) or decay_lambda < 0.0:
            raise PolicyValidationError("INVALID_DECAY_LAMBDA", "proximity_decay_lambda must be >= 0")

        buf_min = int(policy.get("maint_buffer_minutes", 0))
        if buf_min < 0 or buf_min > 120:
            raise PolicyValidationError("INVALID_MAINT_BUFFER", "maint_buffer_minutes must lie in [0, 120]")

        # Versioned maintenance strategy: optional disabled half-open windows that batch
        # schedules must exclude under the currently active policy generation.
        policy_windows = policy.get("maint_windows")
        if policy_windows is not None:
            if not isinstance(policy_windows, list):
                raise PolicyValidationError("INVALID_MAINT_WINDOWS", "policy.maint_windows must be a list")
            for idx, row in enumerate(policy_windows):
                try:
                    MaintWindow.from_mapping(row)
                except Exception as exc:  # MaintFilterError carries its own domain code
                    code = getattr(exc, "code", "INVALID_MAINT_WINDOW")
                    raise PolicyValidationError(
                        code, f"policy.maint_windows[{idx}] is invalid: {exc}"
                    ) from exc

        return policy

    def get_active_policy(self) -> PolicySnapshot:
        """Read current active policy snapshot from SQLite WAL."""
        conn = self.db.read_only()
        try:
            row = conn.execute(
                """
                SELECT pv.version, pv.config_hash, pv.policy_json, pv.author,
                       pv.reason, pv.created_at, pv.source_action, pv.parent_version
                FROM policy_active_pointer ptr
                JOIN policy_versions pv ON pv.version = ptr.active_version
                WHERE ptr.singleton_id = 1
                """
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            raise PolicyValidationError("VAULT_NOT_BOOTSTRAPPED", "policy vault has no active version")
        return self._row_to_snapshot(row)

    def get_version(self, version: int) -> PolicySnapshot:
        """Fetch an immutable historical policy version."""
        conn = self.db.read_only()
        try:
            row = conn.execute(
                """
                SELECT version, config_hash, policy_json, author, reason, created_at, source_action, parent_version
                FROM policy_versions
                WHERE version = ?
                """,
                (version,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            raise PolicyValidationError("UNKNOWN_POLICY_VERSION", f"policy version {version} does not exist")
        return self._row_to_snapshot(row)

    def list_history(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent policy versions and audit log transitions."""
        conn = self.db.read_only()
        try:
            rows = conn.execute(
                """
                SELECT version, config_hash, author, reason, created_at, source_action, parent_version
                FROM policy_versions
                ORDER BY version DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        finally:
            conn.close()
        return [
            {
                "version": int(r["version"]),
                "config_hash": str(r["config_hash"]),
                "author": str(r["author"]),
                "reason": str(r["reason"]),
                "created_at": str(r["created_at"]),
                "source_action": str(r["source_action"]),
                "parent_version": r["parent_version"],
            }
            for r in rows
        ]

    def publish_policy(
        self,
        new_policy: Mapping[str, Any],
        expected_version: int,
        author: str = "track_ops",
        reason: str = "policy_update",
    ) -> PolicyBroadcastSummary:
        """Atomically publish a new policy version using BEGIN IMMEDIATE optimistic locking."""
        normalized = self.validate_policy(new_policy)
        new_hash = compute_canonical_hash(normalized)
        policy_json = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        now = _utc_now_iso()

        prev_version = 0
        prev_hash = ""
        new_version = 0

        try:
            with self.db.immediate_tx() as conn:
                ptr = conn.execute(
                    "SELECT active_version, config_hash FROM policy_active_pointer WHERE singleton_id = 1"
                ).fetchone()
                if ptr is None:
                    raise PolicyValidationError("VAULT_NOT_BOOTSTRAPPED", "policy vault must be bootstrapped first")
                prev_version = int(ptr["active_version"])
                prev_hash = str(ptr["config_hash"])
                if prev_version != int(expected_version):
                    raise StalePolicyCommitError(int(expected_version), prev_version)

                max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_v FROM policy_versions").fetchone()
                new_version = int(max_row["max_v"]) + 1
                conn.execute(
                    """
                    INSERT INTO policy_versions (
                        version, config_hash, policy_json, author, reason, created_at, source_action, parent_version
                    ) VALUES (?, ?, ?, ?, ?, ?, 'publish', ?)
                    """,
                    (new_version, new_hash, policy_json, author, reason, now, prev_version),
                )
                conn.execute(
                    """
                    UPDATE policy_active_pointer
                    SET active_version = ?, config_hash = ?, updated_at = ?
                    WHERE singleton_id = 1
                    """,
                    (new_version, new_hash, now),
                )
                conn.execute(
                    """
                    INSERT INTO policy_audit_log (
                        action, expected_version, resulting_version, config_hash, actor, outcome, detail, recorded_at
                    ) VALUES ('publish', ?, ?, ?, ?, 'COMMITTED', ?, ?)
                    """,
                    (expected_version, new_version, new_hash, author, reason, now),
                )
        except StalePolicyCommitError as exc:
            self._record_rejected_attempt("publish", expected_version, exc.actual_version, author, str(exc))
            raise

        invalidated = self._broadcast_config_hash(new_hash)
        return PolicyBroadcastSummary(
            action="publish",
            previous_version=prev_version,
            active_version=new_version,
            previous_config_hash=prev_hash,
            active_config_hash=new_hash,
            invalidated_targets=invalidated,
        )

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        author: str = "track_ops",
        reason: str = "policy_rollback",
    ) -> PolicyBroadcastSummary:
        """Roll back to a historical policy version as a new monotonic generation under optimistic lock."""
        now = _utc_now_iso()
        prev_version = 0
        prev_hash = ""
        new_version = 0
        target_hash = ""

        try:
            with self.db.immediate_tx() as conn:
                ptr = conn.execute(
                    "SELECT active_version, config_hash FROM policy_active_pointer WHERE singleton_id = 1"
                ).fetchone()
                if ptr is None:
                    raise PolicyValidationError("VAULT_NOT_BOOTSTRAPPED", "policy vault must be bootstrapped first")
                prev_version = int(ptr["active_version"])
                prev_hash = str(ptr["config_hash"])
                if prev_version != int(expected_version):
                    raise StalePolicyCommitError(int(expected_version), prev_version)

                target_row = conn.execute(
                    "SELECT version, config_hash, policy_json FROM policy_versions WHERE version = ?",
                    (int(target_version),),
                ).fetchone()
                if target_row is None:
                    raise PolicyValidationError(
                        "UNKNOWN_ROLLBACK_TARGET",
                        f"rollback target version {target_version} does not exist",
                    )

                target_hash = str(target_row["config_hash"])
                target_json = str(target_row["policy_json"])
                max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_v FROM policy_versions").fetchone()
                new_version = int(max_row["max_v"]) + 1
                conn.execute(
                    """
                    INSERT INTO policy_versions (
                        version, config_hash, policy_json, author, reason, created_at, source_action, parent_version
                    ) VALUES (?, ?, ?, ?, ?, ?, 'rollback', ?)
                    """,
                    (new_version, target_hash, target_json, author, reason, now, int(target_version)),
                )
                conn.execute(
                    """
                    UPDATE policy_active_pointer
                    SET active_version = ?, config_hash = ?, updated_at = ?
                    WHERE singleton_id = 1
                    """,
                    (new_version, target_hash, now),
                )
                conn.execute(
                    """
                    INSERT INTO policy_audit_log (
                        action, expected_version, resulting_version, config_hash, actor, outcome, detail, recorded_at
                    ) VALUES ('rollback', ?, ?, ?, ?, 'COMMITTED', ?, ?)
                    """,
                    (expected_version, new_version, target_hash, author, f"rollback_to={target_version}:{reason}", now),
                )
        except StalePolicyCommitError as exc:
            self._record_rejected_attempt("rollback", expected_version, exc.actual_version, author, str(exc))
            raise

        invalidated = self._broadcast_config_hash(target_hash)
        return PolicyBroadcastSummary(
            action="rollback",
            previous_version=prev_version,
            active_version=new_version,
            previous_config_hash=prev_hash,
            active_config_hash=target_hash,
            invalidated_targets=invalidated,
        )

    def _record_rejected_attempt(
        self,
        action: str,
        expected_version: int,
        actual_version: int,
        actor: str,
        detail: str,
    ) -> None:
        now = _utc_now_iso()
        with self.db.immediate_tx() as conn:
            ptr = conn.execute("SELECT config_hash FROM policy_active_pointer WHERE singleton_id = 1").fetchone()
            active_hash = str(ptr["config_hash"]) if ptr is not None else "unknown"
            conn.execute(
                """
                INSERT INTO policy_audit_log (
                    action, expected_version, resulting_version, config_hash, actor, outcome, detail, recorded_at
                ) VALUES (?, ?, ?, ?, ?, 'REJECTED_STALE', ?, ?)
                """,
                (action, expected_version, actual_version, active_hash, actor, detail, now),
            )

    def _broadcast_config_hash(self, new_config_hash: str) -> dict[str, int]:
        cleared: dict[str, int] = {}
        for module_name, callback in self._subscribers.items():
            cleared[module_name] = int(callback(new_config_hash))
        return cleared

    @staticmethod
    def _row_to_snapshot(row: Any) -> PolicySnapshot:
        return PolicySnapshot(
            version=int(row["version"]),
            config_hash=str(row["config_hash"]),
            policy=json.loads(str(row["policy_json"])),
            author=str(row["author"]),
            reason=str(row["reason"]),
            created_at=str(row["created_at"]),
            source_action=str(row["source_action"]),
            parent_version=int(row["parent_version"]) if row["parent_version"] is not None else None,
        )
