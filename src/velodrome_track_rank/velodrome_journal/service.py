"""SHA-256 hash-chained decision journal backed by SQLite WAL and atomic JSON export."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from velodrome_track_rank.velodrome_wal_db import VelodromeWalDb, atomic_write_json

from .contracts import (
    GENESIS_PREV_HASH,
    ChainVerificationReport,
    JournalEntryRecord,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_journal_entry_hash(
    *,
    entry_id: str,
    config_hash: str,
    prev_hash: str,
    payload: Mapping[str, Any],
) -> str:
    """Compute canonical SHA-256 digest binding entry_id, config_hash, prev_hash, and payload."""
    envelope = {
        "entry_id": entry_id,
        "config_hash": config_hash,
        "prev_hash": prev_hash,
        "payload": payload,
    }
    encoded = json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class JournalVerificationCache:
    """Config-hash-bound verification cache invalidated on policy generation changes."""

    def __init__(self, active_config_hash: str = "bootstrap") -> None:
        self.active_config_hash = active_config_hash
        self._cached_report: ChainVerificationReport | None = None
        self.invalidation_count: int = 0

    def invalidate_for_config(self, new_config_hash: str) -> int:
        cleared = 1 if self._cached_report is not None else 0
        if new_config_hash != self.active_config_hash:
            self._cached_report = None
            self.active_config_hash = new_config_hash
            self.invalidation_count += 1
        return cleared

    def mark_dirty(self) -> None:
        self._cached_report = None

    def get(self, config_hash: str) -> ChainVerificationReport | None:
        if config_hash != self.active_config_hash or self._cached_report is None:
            return None
        rep = self._cached_report
        if rep.active_config_hash != config_hash:
            return None
        return ChainVerificationReport(
            valid=rep.valid,
            total_entries=rep.total_entries,
            head_hash=rep.head_hash,
            active_config_hash=rep.active_config_hash,
            broken_seq=rep.broken_seq,
            failure_reason=rep.failure_reason,
            cache_hit=True,
            entries=rep.entries,
        )

    def put(self, config_hash: str, report: ChainVerificationReport) -> None:
        if config_hash != self.active_config_hash:
            return
        self._cached_report = report


class VelodromeJournalService:
    """Append-only hash-chained ranking journal with atomic JSON snapshot export."""

    def __init__(
        self,
        db: VelodromeWalDb,
        cache: JournalVerificationCache | None = None,
    ) -> None:
        self.db = db
        self.cache = cache or JournalVerificationCache()

    def invalidate_cache(self, new_config_hash: str) -> int:
        """Invalidate verification cache when policy vault rotates config_hash."""
        return self.cache.invalidate_for_config(new_config_hash)

    def append_decision(
        self,
        entry_id: str,
        config_hash: str,
        payload: Mapping[str, Any],
    ) -> JournalEntryRecord:
        """Append a signed ranking decision record linked to the current chain head."""
        if self.cache.active_config_hash != config_hash:
            self.cache.invalidate_for_config(config_hash)

        payload_copy = json.loads(json.dumps(dict(payload), sort_keys=True))
        payload_json = json.dumps(payload_copy, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        recorded_at = _utc_now_iso()

        with self.db.immediate_tx() as conn:
            tail = conn.execute(
                "SELECT entry_hash FROM velodrome_journal_entries ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(tail["entry_hash"]) if tail is not None else GENESIS_PREV_HASH
            entry_hash = compute_journal_entry_hash(
                entry_id=entry_id,
                config_hash=config_hash,
                prev_hash=prev_hash,
                payload=payload_copy,
            )
            cur = conn.execute(
                """
                INSERT INTO velodrome_journal_entries (
                    entry_id, config_hash, prev_hash, entry_hash, payload_json, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (entry_id, config_hash, prev_hash, entry_hash, payload_json, recorded_at),
            )
            seq = int(cur.lastrowid)

        self.cache.mark_dirty()
        return JournalEntryRecord(
            seq=seq,
            entry_id=entry_id,
            config_hash=config_hash,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            payload=payload_copy,
            recorded_at=recorded_at,
        )

    def verify_chain(self, expected_config_hash: str | None = None) -> ChainVerificationReport:
        """Verify linkage and SHA-256 digests across every row in the decision ledger."""
        cfg = expected_config_hash or self.cache.active_config_hash
        if self.cache.active_config_hash != cfg:
            self.cache.invalidate_for_config(cfg)
        cached = self.cache.get(cfg)
        if cached is not None:
            return cached

        conn = self.db.read_only()
        try:
            rows = conn.execute(
                """
                SELECT seq, entry_id, config_hash, prev_hash, entry_hash, payload_json, recorded_at
                FROM velodrome_journal_entries
                ORDER BY seq ASC
                """
            ).fetchall()
        finally:
            conn.close()

        expected_prev = GENESIS_PREV_HASH
        records: list[JournalEntryRecord] = []
        broken_seq: int | None = None
        failure_reason = ""

        for row in rows:
            seq = int(row["seq"])
            entry_id = str(row["entry_id"])
            row_cfg = str(row["config_hash"])
            prev_hash = str(row["prev_hash"])
            entry_hash = str(row["entry_hash"])
            recorded_at = str(row["recorded_at"])

            try:
                payload = json.loads(str(row["payload_json"]))
            except json.JSONDecodeError:
                broken_seq = seq
                failure_reason = "CORRUPT_PAYLOAD_JSON"
                break

            records.append(
                JournalEntryRecord(
                    seq=seq,
                    entry_id=entry_id,
                    config_hash=row_cfg,
                    prev_hash=prev_hash,
                    entry_hash=entry_hash,
                    payload=payload,
                    recorded_at=recorded_at,
                )
            )
            if prev_hash != expected_prev:
                broken_seq = seq
                failure_reason = f"PREV_HASH_MISMATCH:expected={expected_prev[:12]},got={prev_hash[:12]}"
                break

            recomputed = compute_journal_entry_hash(
                entry_id=entry_id,
                config_hash=row_cfg,
                prev_hash=prev_hash,
                payload=payload,
            )
            if recomputed != entry_hash:
                broken_seq = seq
                failure_reason = f"ENTRY_DIGEST_MISMATCH:expected={recomputed[:12]},got={entry_hash[:12]}"
                break
            expected_prev = entry_hash

        head_hash = records[-1].entry_hash if records else GENESIS_PREV_HASH
        report = ChainVerificationReport(
            valid=(broken_seq is None),
            total_entries=len(rows),
            head_hash=head_hash,
            active_config_hash=cfg,
            broken_seq=broken_seq,
            failure_reason=failure_reason,
            cache_hit=False,
            entries=tuple(records),
        )
        if report.valid:
            self.cache.put(cfg, report)
        return report

    def export_atomic_json(
        self,
        output_path: str | Path,
        expected_config_hash: str | None = None,
    ) -> dict[str, Any]:
        """Verify chain and export full audit snapshot atomically via fsync + os.replace."""
        report = self.verify_chain(expected_config_hash=expected_config_hash)
        payload = {
            "exported_at": _utc_now_iso(),
            "chain_valid": report.valid,
            "total_entries": report.total_entries,
            "head_hash": report.head_hash,
            "active_config_hash": report.active_config_hash,
            "broken_seq": report.broken_seq,
            "failure_reason": report.failure_reason,
            "entries": [entry.to_dict() for entry in report.entries],
        }
        export_digest = atomic_write_json(output_path, payload)
        return {
            "output_path": str(Path(output_path).resolve()),
            "export_digest": export_digest,
            "chain_valid": report.valid,
            "total_entries": report.total_entries,
            "head_hash": report.head_hash,
        }
