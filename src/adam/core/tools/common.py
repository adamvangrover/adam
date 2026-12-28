"""Shared input checks, hashing and PROV-O records for the deterministic tools."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
KERNEL = "adam.core.tools.v1"


class ToolInputError(ValueError):
    """The inputs cannot support a trustworthy number."""


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value: Any, name: str, *, minimum: Decimal | None = Decimal(0)) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ToolInputError(f"{name} must be a number")
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        raise ToolInputError(f"{name} must be a number") from None
    if not parsed.is_finite():
        raise ToolInputError(f"{name} must be finite")
    if minimum is not None and parsed < minimum:
        raise ToolInputError(f"{name} must be at least {minimum}")
    return parsed


def as_float(value: Decimal | None, places: int = 6) -> float | None:
    return None if value is None else round(float(value), places)


def prov(activity: str, inputs: Any, sources: list[str]) -> list[dict[str, Any]]:
    return [{
        "activity": activity,
        "prov:wasAssociatedWith": KERNEL,
        "prov:used": sources,
        "input_sha256": canonical_sha256(inputs),
        "prov:endedAtTime": datetime.now(timezone.utc).isoformat(),
    }]
