"""Append-only W3C PROV-O JSONL and OpenTelemetry span metadata emitter."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import otel_keys

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProvLogger:
    """Writes append-only W3C PROV-O JSONL records under logs/lab_runs/<run_id>/."""

    def __init__(self, run_id: str, base_dir: Path | None = None) -> None:
        if not _SAFE_RUN_ID_RE.match(run_id) or ".." in run_id:
            raise ValueError(f"Invalid run_id for log directory: {run_id!r}")
        self._run_id = run_id
        root = (base_dir or Path("logs/lab_runs")).resolve()
        self._run_dir = (root / run_id).resolve()
        if not self._run_dir.is_relative_to(root):
            raise PermissionError(f"Log directory escapes root: {self._run_dir}")
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._ledger_path = self._run_dir / "prov_o.jsonl"

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def run_dir(self) -> Path:
        return self._run_dir

    @property
    def ledger_path(self) -> Path:
        return self._ledger_path

    @property
    def ledger_uri(self) -> str:
        return self._ledger_path.as_uri()

    def _append(self, record: dict[str, Any]) -> str:
        event_id = record["prov:id"]
        line = json.dumps(record, sort_keys=True, separators=(",", ":"))
        with self._ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{line}\n")
        return str(event_id)

    def emit_activity(
        self,
        activity_type: str,
        *,
        boot_sha256: str | None = None,
        otel_attributes: dict[str, Any] | None = None,
        used: list[str] | None = None,
        generated: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Emit an append-only W3C PROV-O prov:Activity record."""
        event_id = f"urn:adam:prov:{uuid.uuid4().hex}"
        attrs: dict[str, Any] = {
            otel_keys.GEN_AI_OPERATION_NAME: activity_type,
            otel_keys.GEN_AI_AGENT_NAME: "env_boot_credit_kernel",
            otel_keys.ADAM_RUN_ID: self._run_id,
            otel_keys.ADAM_PATH_BOUNDARY: "PATH_B_LAB",
            otel_keys.ADAM_PROV_O_EVENT_ID: event_id,
        }
        if boot_sha256 is not None:
            attrs[otel_keys.ADAM_BOOT_SHA256] = boot_sha256
        if otel_attributes:
            attrs.update(otel_attributes)

        record: dict[str, Any] = {
            "@context": {"prov": "http://www.w3.org/ns/prov#"},
            "prov:type": "prov:Activity",
            "prov:id": event_id,
            "activity_type": activity_type,
            "timestamp_utc": _utc_now_iso(),
            "run_id": self._run_id,
            "prov:used": used or [],
            "prov:generated": generated or [],
            "otel_attributes": attrs,
            "metadata": metadata or {},
        }
        return self._append(record)

    def emit_failure(self, stage: str, reason: str, metadata: dict[str, Any] | None = None) -> str:
        """Emit an immutable W3C PROV-O boot or runtime failure event."""
        return self.emit_activity(
            "boot_abort",
            otel_attributes={
                otel_keys.ADAM_BOOT_STAGE: stage,
                otel_keys.ADAM_BOOT_STATUS: "ABORTED",
            },
            metadata={"stage": stage, "reason": reason, **(metadata or {})},
        )

    def read_events(self) -> list[dict[str, Any]]:
        if not self._ledger_path.exists():
            return []
        lines = self._ledger_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
