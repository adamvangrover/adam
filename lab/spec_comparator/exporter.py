"""Producer-side canonical NDJSON exporter with blinding strip and size enforcement.

Strips chain-of-thought, confidence scores, producer family identifiers, and any
non-schema metadata before serializing records into deterministic UTF-8 LF NDJSON.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .schemas import ExportRecord, canonical_json_bytes, sha256_bytes

# Mirrors core.engine.harness.h_ctrl.UNBLINDING_KEYS + lab.routing_benchmarks.h_ver_arbitrator
# without requiring optional heavy harness dependencies at import time.
UNBLINDING_KEYS: frozenset[str] = frozenset(
    {
        "reasoning",
        "reasoning_trace",
        "chain_of_thought",
        "cot",
        "thinking",
        "thoughts",
        "rationale",
        "scratchpad",
        "stated_confidence",
        "confidence",
        "dag_confidence",
        "self_assessment",
        "answer",
    }
)

_ALLOWED_RECORD_KEYS: frozenset[str] = frozenset(ExportRecord.model_fields.keys())


class ExportCapacityError(ValueError):
    """Raised when a serialized export exceeds ``max_export_bytes``."""


def _strip_unblinding_recursive(value: Any) -> Any:
    """Recursively drop CoT, reasoning, and confidence keys from nested data."""
    if isinstance(value, Mapping):
        return {
            str(k): _strip_unblinding_recursive(v)
            for k, v in value.items()
            if str(k).lower() not in UNBLINDING_KEYS
        }
    if isinstance(value, list):
        return [_strip_unblinding_recursive(item) for item in value]
    if isinstance(value, tuple):
        return [_strip_unblinding_recursive(item) for item in value]
    return value


def sanitize_record_for_blind_export(record: ExportRecord | Mapping[str, Any]) -> ExportRecord:
    """Strip unblinding fields, extra metadata, and ``producer_family`` from one record."""
    raw = record.model_dump(mode="json") if isinstance(record, ExportRecord) else dict(record)
    stripped = _strip_unblinding_recursive(raw)
    if not isinstance(stripped, dict):
        raise TypeError("Export record must serialize to a JSON object")
    filtered = {k: v for k, v in stripped.items() if k in _ALLOWED_RECORD_KEYS}
    filtered["producer_family"] = None
    return ExportRecord.model_validate(filtered)


def serialize_records_to_ndjson_bytes(
    records: Sequence[ExportRecord | Mapping[str, Any]],
    *,
    max_export_bytes: int = 1_048_576,
) -> bytes:
    """Serialize sanitized records into deterministic UTF-8 LF NDJSON bytes."""
    if max_export_bytes <= 0:
        raise ValueError("max_export_bytes must be positive")
    if not records:
        raise ValueError("Cannot export an empty record list")

    lines: list[bytes] = []
    total_bytes = 0
    for rec in records:
        sanitized = sanitize_record_for_blind_export(rec)
        line = canonical_json_bytes(sanitized.model_dump(mode="json")) + b"\n"
        total_bytes += len(line)
        if total_bytes > max_export_bytes:
            raise ExportCapacityError(
                f"Serialized NDJSON exceeds max_export_bytes ({total_bytes} > {max_export_bytes})"
            )
        lines.append(line)

    payload = b"".join(lines)
    # Verify strict UTF-8 round-trip before writing.
    payload.decode("utf-8", errors="strict")
    return payload


def export_to_ndjson(
    records: Sequence[ExportRecord | Mapping[str, Any]],
    out_path: Path,
    *,
    max_export_bytes: int = 1_048_576,
) -> str:
    """Write canonical blind NDJSON to *out_path* and return its SHA-256 hex digest."""
    payload = serialize_records_to_ndjson_bytes(records, max_export_bytes=max_export_bytes)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)
    return sha256_bytes(payload)
