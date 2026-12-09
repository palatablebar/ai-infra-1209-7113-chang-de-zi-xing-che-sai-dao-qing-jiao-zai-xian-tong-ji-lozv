"""Contracts for tamper-evident SHA-256 hash-chained decision ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

GENESIS_PREV_HASH = "0" * 64


class JournalIntegrityError(RuntimeError):
    """Raised when hash chain linkage or digest recomputation fails."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class JournalEntryRecord:
    """Single immutable decision audit row chained by SHA-256 digest."""

    seq: int
    entry_id: str
    config_hash: str
    prev_hash: str
    entry_hash: str
    payload: dict[str, Any]
    recorded_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "entry_id": self.entry_id,
            "config_hash": self.config_hash,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "payload": dict(self.payload),
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True)
class ChainVerificationReport:
    """Result of full-chain hash verification across persisted journal rows."""

    valid: bool
    total_entries: int
    head_hash: str
    active_config_hash: str
    broken_seq: int | None = None
    failure_reason: str = ""
    cache_hit: bool = False
    entries: tuple[JournalEntryRecord, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "total_entries": self.total_entries,
            "head_hash": self.head_hash,
            "active_config_hash": self.active_config_hash,
            "broken_seq": self.broken_seq,
            "failure_reason": self.failure_reason,
            "cache_hit": self.cache_hit,
            "entries": [item.to_dict() for item in self.entries],
        }
