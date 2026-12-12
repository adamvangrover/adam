"""Frozen context fabric (Invariant F): content-addressed snapshots of the context each decision uses.

A context is canonicalized (sorted-key compact JSON, UTF-8, non-finite numbers rejected) and stored under the
SHA-256 of those bytes. ``run_decision`` freezes the source context, hands the decision a read-only view decoded
from the frozen bytes (``MappingProxyType``/tuples, so writing to it raises), then re-hashes the source and the
stored snapshot. Any drift withholds the result: source mutation → HOLD (exit 2, re-freeze and re-run under review);
a snapshot (in memory or on disk) whose bytes no longer hash to its key, an uncanonicalizable context or a decision
error, including an attempt to write to the view → FAIL (exit 4). Nothing is silently accepted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping

EXIT_CODES = {"PASS": 0, "HOLD": 2, "FAIL": 4}


class ContextFabricError(RuntimeError):
    """The context cannot be canonicalized, or a stored snapshot failed its digest check (Layer 0 FAIL)."""


def canonicalize(context: Any) -> bytes:
    """Deterministic bytes for JSON-native content; key order and whitespace never change the digest."""
    try:
        return json.dumps(context, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:  # ValueError covers UnicodeEncodeError (unpaired surrogates)
        raise ContextFabricError(f"context is not canonical JSON: {exc}") from exc


def _read_only(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _read_only(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_read_only(v) for v in value)
    return value


def context_digest(context: Any) -> str:
    return hashlib.sha256(canonicalize(context)).hexdigest()


@dataclass(frozen=True)
class Decision:
    status: str
    context_sha256: str | None
    result: Any = None
    findings: list[str] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.status]


class ContextFabric:
    """Content-addressed snapshot store; in-memory, mirrored to ``root/<sha256>.json`` when ``root`` is set."""

    def __init__(self, root: Path | None = None) -> None:
        self._store: dict[str, bytes] = {}
        self.root = root

    def freeze(self, context: Any) -> str:
        data = canonicalize(context)
        digest = hashlib.sha256(data).hexdigest()
        self._store[digest] = data
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            path = self.root / f"{digest}.json"
            if not path.exists():
                path.write_bytes(data)
        return digest

    def _bytes(self, digest: str) -> bytes:
        """Verified snapshot bytes; with ``root`` set the disk copy must exist and verify too."""
        copies = [self._store[digest]] if digest in self._store else []
        if self.root is not None:
            path = self.root / f"{digest}.json"
            copies.append(path.read_bytes() if path.is_file() else None)
        if not copies or (self.root is not None and copies[-1] is None and digest not in self._store):
            raise ContextFabricError(f"snapshot {digest} not found")
        for data in copies:
            if data is None or hashlib.sha256(data).hexdigest() != digest:
                raise ContextFabricError(f"snapshot {digest} failed its digest check")
        return copies[0]

    def get(self, digest: str) -> Any:
        """A fresh copy of the frozen context, verified against its key; callers cannot mutate the snapshot."""
        return json.loads(self._bytes(digest))

    def view(self, digest: str) -> Any:
        """A verified, read-only view of the frozen context (writes raise ``TypeError``/``AttributeError``)."""
        return _read_only(self.get(digest))

    def verify(self, digest: str, context: Any) -> list[str]:
        """Findings if ``context`` no longer matches the snapshot ``digest`` (empty list = unchanged)."""
        live = context_digest(context)
        return [] if live == digest else [f"context digest mismatch: frozen {digest}, now {live}"]


def run_decision(fabric: ContextFabric, source: Any, decide: Callable[[Any], Any]) -> Decision:
    """Run ``decide`` on a read-only frozen view of ``source``; return its result only if no context drifted."""
    try:
        digest = fabric.freeze(source)
        view = fabric.view(digest)
    except (ContextFabricError, OSError) as exc:  # unreadable/unwritable mirror fails closed
        return Decision("FAIL", None, findings=[str(exc)])
    try:
        result = decide(view)
    except Exception as exc:  # fail closed: an aborted decision never yields a result
        return Decision("FAIL", digest, findings=[f"decision raised {type(exc).__name__}: {exc}"])
    try:
        fabric.get(digest)
        findings = [f"source {f}" for f in fabric.verify(digest, source)]
    except (ContextFabricError, OSError) as exc:  # unreadable/unwritable mirror fails closed
        return Decision("FAIL", digest, findings=[str(exc)])
    if findings:
        return Decision("HOLD", digest, findings=findings)
    return Decision("PASS", digest, result=result)
