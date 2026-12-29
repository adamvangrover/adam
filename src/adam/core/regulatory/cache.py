"""Compliance-isolated tiered caching with webhook invalidation and negative caching."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Set


def build_composite_cache_key(
    tenant_id: str,
    jurisdiction: str,
    policy_version: str,
    normalized_intent: str,
    active_golden_source_hash: str,
) -> str:
    """Build a compliance-isolated composite SHA-256 cache key.

    Never key regulatory cache entries on semantic similarity alone.
    """
    payload = (
        f"{tenant_id}|{jurisdiction}|{policy_version}|"
        f"{normalized_intent}|{active_golden_source_hash}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class CacheEntry:
    key: str
    value: Any
    expires_at: float
    is_negative: bool = False
    tenant_id: str = ""
    policy_version: str = ""
    source_systems: Set[str] = field(default_factory=set)


class ComplianceIsolatedCache:
    """Tiered compliance cache supporting event-driven invalidation and negative caching."""

    def __init__(
        self,
        *,
        default_ttl_seconds: float = 300.0,
        negative_ttl_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.default_ttl_seconds = default_ttl_seconds
        self.negative_ttl_seconds = negative_ttl_seconds
        self._clock = clock
        self._store: Dict[str, CacheEntry] = {}

    def get(self, key: str) -> Optional[CacheEntry]:
        entry = self._store.get(key)
        if entry is None:
            return None
        if self._clock() >= entry.expires_at:
            self._store.pop(key, None)
            return None
        return entry

    def set(
        self,
        key: str,
        value: Any,
        *,
        tenant_id: str,
        policy_version: str,
        source_systems: Optional[Set[str]] = None,
        ttl_seconds: Optional[float] = None,
        is_negative: bool = False,
    ) -> CacheEntry:
        ttl = (
            ttl_seconds
            if ttl_seconds is not None
            else (self.negative_ttl_seconds if is_negative else self.default_ttl_seconds)
        )
        entry = CacheEntry(
            key=key,
            value=value,
            expires_at=self._clock() + ttl,
            is_negative=is_negative,
            tenant_id=tenant_id,
            policy_version=policy_version,
            source_systems=set(source_systems or ()),
        )
        self._store[key] = entry
        return entry

    def set_negative(
        self,
        key: str,
        reason: str,
        *,
        tenant_id: str,
        policy_version: str,
        source_systems: Optional[Set[str]] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> CacheEntry:
        """Cache a verified abstention with a short TTL to prevent repeated agent loops."""
        value: Dict[str, Any] = dict(payload) if payload else {}
        value.update({"abstained": True, "reason": reason})
        return self.set(
            key,
            value,
            tenant_id=tenant_id,
            policy_version=policy_version,
            source_systems=source_systems,
            ttl_seconds=self.negative_ttl_seconds,
            is_negative=True,
        )

    def handle_golden_source_webhook(
        self,
        *,
        source_system: Optional[str] = None,
        tenant_id: Optional[str] = None,
        policy_version: Optional[str] = None,
    ) -> int:
        """Purge all cache entries affected by an upstream golden-source or policy change."""
        to_remove = []
        for key, entry in self._store.items():
            matches_source = source_system is None or source_system in entry.source_systems
            matches_tenant = tenant_id is None or entry.tenant_id == tenant_id
            matches_policy = policy_version is None or entry.policy_version == policy_version
            if matches_source and matches_tenant and matches_policy:
                to_remove.append(key)
        for key in to_remove:
            self._store.pop(key, None)
        return len(to_remove)

    def __len__(self) -> int:
        now = self._clock()
        expired = [k for k, v in self._store.items() if now >= v.expires_at]
        for k in expired:
            self._store.pop(k, None)
        return len(self._store)
