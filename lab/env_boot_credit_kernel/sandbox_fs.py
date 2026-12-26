"""Read-only path-confined filesystem loader with Sentinel quarantine checks."""

from __future__ import annotations

import hashlib
import json
import urllib.parse
from pathlib import Path, PurePosixPath
from typing import Any, Final

QUARANTINED_PATHS: Final[frozenset[str]] = frozenset(
    {
        "src/antigravity_ide/server.py",
        "services/webapp/client/pnpm-lock.yaml",
    }
)

_WINDOWS_DRIVE_CHARS: Final[frozenset[str]] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
)


class PathConfinementError(PermissionError):
    """Raised when a path escapes allowed_root or violates security policy."""


def _normalize_posix(raw_path: str) -> str:
    return PurePosixPath(raw_path.replace("\\", "/")).as_posix()


def check_quarantined_path(raw_path: str) -> None:
    """Abort if raw_path matches or sits under a Sentinel quarantined path."""
    if "\x00" in raw_path:
        raise PathConfinementError("Null byte detected in path.")
    decoded = urllib.parse.unquote(raw_path)
    if "\x00" in decoded:
        raise PathConfinementError("URL-encoded null byte detected in path.")
    norm = _normalize_posix(decoded).lstrip("./")
    for quarantined in QUARANTINED_PATHS:
        if norm == quarantined or norm.endswith(f"/{quarantined}") or norm.startswith(f"{quarantined}/"):
            raise PathConfinementError(f"Sentinel quarantined path blocked: {quarantined}")


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SandboxFS:
    """Read-only filesystem loader confined strictly under allowed_root."""

    def __init__(self, allowed_root: Path) -> None:
        self._allowed_root = allowed_root.resolve()
        if not self._allowed_root.exists() or not self._allowed_root.is_dir():
            raise PathConfinementError(f"allowed_root does not exist or is not a directory: {allowed_root}")

    @property
    def allowed_root(self) -> Path:
        return self._allowed_root

    def resolve_confined(self, relative_path: str) -> Path:
        """Validate and resolve a relative path strictly inside allowed_root."""
        if not relative_path or not isinstance(relative_path, str):
            raise PathConfinementError("Path must be a non-empty string.")
        if "\x00" in relative_path:
            raise PathConfinementError("Null byte detected in path.")

        lower_raw = relative_path.lower()
        if "%2e%2e" in lower_raw or "%252e" in lower_raw or "%00" in lower_raw:
            raise PathConfinementError(f"Encoded path traversal or null byte blocked: {relative_path!r}")

        decoded = urllib.parse.unquote(relative_path)
        if "\x00" in decoded or "%2e%2e" in decoded.lower():
            raise PathConfinementError(f"Decoded traversal or null byte blocked: {relative_path!r}")

        if decoded.startswith(("/", "\\")) or Path(decoded).is_absolute():
            raise PathConfinementError(f"Absolute path blocked: {relative_path!r}")
        if len(decoded) >= 2 and decoded[0] in _WINDOWS_DRIVE_CHARS and decoded[1] == ":":
            raise PathConfinementError(f"Drive-letter absolute path blocked: {relative_path!r}")

        parts = decoded.replace("\\", "/").split("/")
        if ".." in parts:
            raise PathConfinementError(f"Parent traversal ('..') blocked: {relative_path!r}")

        check_quarantined_path(decoded)

        candidate = self._allowed_root / decoded
        if candidate.is_symlink():
            target = candidate.resolve()
            if not target.is_relative_to(self._allowed_root):
                raise PathConfinementError(f"Symlink escape blocked: {relative_path!r}")

        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._allowed_root):
            raise PathConfinementError(f"Resolved path escapes allowed_root: {relative_path!r}")

        rel_posix = resolved.relative_to(self._allowed_root).as_posix()
        check_quarantined_path(rel_posix)
        return resolved

    def read_bytes(self, relative_path: str) -> bytes:
        target = self.resolve_confined(relative_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Read-only artifact not found: {relative_path}")
        return target.read_bytes()

    def read_text(self, relative_path: str, encoding: str = "utf-8") -> str:
        return self.read_bytes(relative_path).decode(encoding)

    def read_json(self, relative_path: str) -> Any:
        return json.loads(self.read_text(relative_path))

    def sha256_file(self, relative_path: str) -> str:
        return compute_sha256_bytes(self.read_bytes(relative_path))
