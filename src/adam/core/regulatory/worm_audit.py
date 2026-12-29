"""Immutable hash-chained WORM audit logger with S3 Object Lock and Azure Blob backends."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, List, Optional, Protocol, Tuple, runtime_checkable

from src.adam.core.regulatory.models import AuditRecord, OTelSpanContext


@runtime_checkable
class WORMStorageBackend(Protocol):
    """Pluggable WORM storage backend for immutable regulatory audit records."""

    def write_record(self, record: AuditRecord, serialized_jsonl: str) -> None: ...


class LocalJSONLWORMBackend:
    """Append-only local JSONL backend for offline/workstation/CI audit logs."""

    def __init__(self, log_path: str | Path = "regulatory_audit_log.jsonl") -> None:
        self.log_path = Path(log_path)

    def write_record(self, record: AuditRecord, serialized_jsonl: str) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(serialized_jsonl + "\n")


class S3ObjectLockBackend:
    """AWS S3 Object Lock (COMPLIANCE mode) WORM backend (7-year default retention).

    Accepts an injected boto3-compatible client for deterministic testing, or
    lazily imports ``boto3`` when run against live AWS.
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "regulatory-audit/",
        *,
        retention_days: int = 2555,
        lock_mode: str = "COMPLIANCE",
        s3_client: Any = None,
    ) -> None:
        if lock_mode not in ("COMPLIANCE", "GOVERNANCE"):
            raise ValueError(f"Unsupported S3 Object Lock mode: {lock_mode!r}")
        self.bucket = bucket
        self.prefix = prefix.rstrip("/") + "/"
        self.retention_days = retention_days
        self.lock_mode = lock_mode
        self._client = s3_client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import boto3  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError("boto3 is required for S3ObjectLockBackend") from exc
            self._client = boto3.client("s3")
        return self._client

    def write_record(self, record: AuditRecord, serialized_jsonl: str) -> None:
        retain_until = datetime.now(timezone.utc) + timedelta(days=self.retention_days)
        key = f"{self.prefix}{record.tenant_id}/{record.trace_id}_{record.record_hash[:12]}.json"
        self._get_client().put_object(
            Bucket=self.bucket,
            Key=key,
            Body=serialized_jsonl.encode("utf-8"),
            ContentType="application/json",
            ObjectLockMode=self.lock_mode,
            ObjectLockRetainUntilDate=retain_until,
            Metadata={
                "trace-id": record.trace_id,
                "record-hash": record.record_hash,
                "prev-log-hash": record.prev_log_hash,
                "gate-status": record.gate_status.value,
            },
        )


class AzureImmutableBlobBackend:
    """Azure Immutable Blob Storage WORM backend (7-year default retention).

    Accepts an injected container client for deterministic testing, or lazily
    imports ``azure.storage.blob`` when run against live Azure.
    """

    def __init__(
        self,
        container_name: str,
        prefix: str = "regulatory-audit/",
        *,
        retention_days: int = 2555,
        container_client: Any = None,
        connection_string: Optional[str] = None,
    ) -> None:
        self.container_name = container_name
        self.prefix = prefix.rstrip("/") + "/"
        self.retention_days = retention_days
        self._container_client = container_client
        self._connection_string = connection_string

    def _get_container_client(self) -> Any:
        if self._container_client is None:
            try:
                from azure.storage.blob import ContainerClient  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError(
                    "azure-storage-blob is required for AzureImmutableBlobBackend"
                ) from exc
            if not self._connection_string:
                raise RuntimeError("connection_string is required when container_client is omitted")
            self._container_client = ContainerClient.from_connection_string(
                self._connection_string, container_name=self.container_name
            )
        return self._container_client

    def write_record(self, record: AuditRecord, serialized_jsonl: str) -> None:
        expiry = datetime.now(timezone.utc) + timedelta(days=self.retention_days)
        blob_name = f"{self.prefix}{record.tenant_id}/{record.trace_id}_{record.record_hash[:12]}.json"
        blob_client = self._get_container_client().get_blob_client(blob_name)
        blob_client.upload_blob(
            serialized_jsonl.encode("utf-8"),
            overwrite=False,
            immutability_policy={"expiry_time": expiry, "policy_mode": "Locked"},
            metadata={
                "trace_id": record.trace_id,
                "record_hash": record.record_hash,
                "gate_status": record.gate_status.value,
            },
        )


def build_otel_context(record: AuditRecord, service_name: str = "adam.regulatory.pipeline") -> OTelSpanContext:
    """Attach an OpenTelemetry-compatible trace/span context to an AuditRecord."""
    trace_hex = hashlib.sha256(record.trace_id.encode("utf-8")).hexdigest()[:32]
    span_seed = f"{record.trace_id}|{record.timestamp_utc}|{record.gate_status.value}"
    span_hex = hashlib.sha256(span_seed.encode("utf-8")).hexdigest()[:16]
    return OTelSpanContext(
        trace_id=trace_hex,
        span_id=span_hex,
        service_name=service_name,
        attributes={
            "adam.tenant_id": record.tenant_id,
            "adam.jurisdiction": record.jurisdiction,
            "adam.policy_version": record.policy_version,
            "adam.gate_status": record.gate_status.value,
            "adam.trigger_reason": record.trigger_reason,
            "adam.resolution_rule": record.conflict_result.resolution_rule,
            "adam.calibrated_confidence": record.verification.calibrated_confidence,
            "adam.citation_faithfulness": record.verification.citation_faithfulness,
            "adam.numeric_consistency": record.verification.numeric_consistency,
        },
    )


class WORMAuditLogger:
    """Hash-chained WORM audit logger with local JSONL and cloud WORM mirroring."""

    def __init__(
        self,
        log_path: str | Path = "regulatory_audit_log.jsonl",
        *,
        backends: Optional[List[WORMStorageBackend]] = None,
        otel_service_name: str = "adam.regulatory.pipeline",
    ) -> None:
        self.log_path = str(log_path)
        self.otel_service_name = otel_service_name
        self.backends: List[WORMStorageBackend] = (
            list(backends) if backends is not None else [LocalJSONLWORMBackend(log_path)]
        )
        self.last_hash = self._load_last_hash(Path(log_path))

    @staticmethod
    def _load_last_hash(path: Path) -> str:
        if not path.is_file():
            return "0" * 64
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return "0" * 64
        last_record = AuditRecord.model_validate_json(lines[-1])
        return last_record.record_hash or ("0" * 64)

    def append(self, record: AuditRecord) -> AuditRecord:
        record.prev_log_hash = self.last_hash
        if record.otel is None:
            record.otel = build_otel_context(record, service_name=self.otel_service_name)
        payload = record.model_dump_json(exclude={"record_hash"})
        record.record_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        serialized = record.model_dump_json()
        for backend in self.backends:
            backend.write_record(record, serialized)
        self.last_hash = record.record_hash
        return record

    @staticmethod
    def verify_chain(log_path: str | Path) -> Tuple[bool, List[str]]:
        """Verify SHA-256 hash-chain integrity across an entire JSONL WORM log."""
        path = Path(log_path)
        if not path.is_file():
            return False, [f"Audit log not found: {path}"]
        expected_prev = "0" * 64
        errors: List[str] = []
        for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                record = AuditRecord.model_validate_json(raw)
            except Exception as exc:
                errors.append(f"Line {idx}: invalid AuditRecord JSON ({exc})")
                continue
            if record.prev_log_hash != expected_prev:
                errors.append(
                    f"Line {idx}: prev_log_hash mismatch ({record.prev_log_hash} != {expected_prev})"
                )
            recomputed = hashlib.sha256(
                record.model_dump_json(exclude={"record_hash"}).encode("utf-8")
            ).hexdigest()
            if record.record_hash != recomputed:
                errors.append(
                    f"Line {idx}: record_hash tampered ({record.record_hash} != {recomputed})"
                )
            expected_prev = record.record_hash
        return len(errors) == 0, errors

    @staticmethod
    def check_otel_completeness(record: AuditRecord) -> bool:
        """Return True iff the record contains complete OpenTelemetry-compatible fields."""
        if record.otel is None:
            return False
        data = json.loads(record.model_dump_json())
        otel = data.get("otel") or {}
        return (
            bool(otel.get("trace_id"))
            and len(str(otel["trace_id"])) >= 16
            and bool(otel.get("span_id"))
            and len(str(otel["span_id"])) >= 16
            and bool(otel.get("service_name"))
            and isinstance(otel.get("attributes"), dict)
            and len(data.get("record_hash", "")) == 64
            and len(data.get("prev_log_hash", "")) == 64
            and len(data.get("cache_key", "")) == 64
        )
