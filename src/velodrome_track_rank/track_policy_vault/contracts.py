"""Contracts for versioned velodrome ranking policies and downstream invalidation events."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class PolicyValidationError(ValueError):
    """Raised when a policy payload violates numeric or schema invariants."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class PolicySnapshot:
    """Immutable persisted ranking policy version."""

    version: int
    config_hash: str
    policy: dict[str, Any]
    author: str
    reason: str
    created_at: str
    source_action: str
    parent_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "config_hash": self.config_hash,
            "policy": dict(self.policy),
            "author": self.author,
            "reason": self.reason,
            "created_at": self.created_at,
            "source_action": self.source_action,
            "parent_version": self.parent_version,
        }


@dataclass(frozen=True)
class PolicyBroadcastSummary:
    """Summary of a committed policy transition and downstream cache invalidation results."""

    action: str
    previous_version: int
    active_version: int
    previous_config_hash: str
    active_config_hash: str
    invalidated_targets: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "previous_version": self.previous_version,
            "active_version": self.active_version,
            "previous_config_hash": self.previous_config_hash,
            "active_config_hash": self.active_config_hash,
            "invalidated_targets": dict(self.invalidated_targets),
        }
