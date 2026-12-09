"""SQLite WAL persistence primitives and atomic file export utilities for velodrome policy and journal."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class VelodromeDbError(RuntimeError):
    """Base persistence exception for velodrome WAL operations."""


class StalePolicyCommitError(VelodromeDbError):
    """Raised when optimistic version precondition fails during policy publish or rollback."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Stale policy commit rejected: expected version {expected_version}, "
            f"active version is {actual_version}"
        )


def compute_canonical_hash(payload: Any) -> str:
    """Return deterministic SHA-256 hex digest over sorted-key canonical JSON."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def atomic_write_json(target_path: str | Path, payload: Any) -> str:
    """Write JSON atomically via same-directory temp file, fsync, and os.replace."""
    dest = Path(target_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        dir_fd = os.open(str(dest.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return compute_canonical_hash(payload)


class VelodromeWalDb:
    """Thread-safe SQLite WAL storage coordinator with BEGIN IMMEDIATE transaction support."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS policy_versions (
        version INTEGER PRIMARY KEY,
        config_hash TEXT NOT NULL,
        policy_json TEXT NOT NULL,
        author TEXT NOT NULL,
        reason TEXT NOT NULL,
        created_at TEXT NOT NULL,
        source_action TEXT NOT NULL,
        parent_version INTEGER
    );

    CREATE TABLE IF NOT EXISTS policy_active_pointer (
        singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
        active_version INTEGER NOT NULL,
        config_hash TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (active_version) REFERENCES policy_versions(version)
    );

    CREATE TABLE IF NOT EXISTS policy_audit_log (
        audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT NOT NULL,
        expected_version INTEGER,
        resulting_version INTEGER NOT NULL,
        config_hash TEXT NOT NULL,
        actor TEXT NOT NULL,
        outcome TEXT NOT NULL,
        detail TEXT NOT NULL,
        recorded_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS velodrome_journal_entries (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        entry_id TEXT NOT NULL UNIQUE,
        config_hash TEXT NOT NULL,
        prev_hash TEXT NOT NULL,
        entry_hash TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        recorded_at TEXT NOT NULL
    );
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured with WAL mode and busy timeout."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self.connect()
            try:
                conn.executescript(self.SCHEMA_SQL)
            finally:
                conn.close()

    @contextmanager
    def immediate_tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire a serialized BEGIN IMMEDIATE transaction and commit or rollback cleanly."""
        with self._lock:
            conn = self.connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def read_only(self) -> sqlite3.Connection:
        """Return a connection for consistent WAL snapshot reads."""
        return self.connect()
