"""Hash-chained W3C PROV-O JSONL audit ledger for ADAM Harness v3.0.

Builds on ``core/provenance/ledger.py`` (``canonical_json``, ``sha256``) using
append-only JSONL writes (never truncating existing ledgers).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from core.provenance.ledger import canonical_json, sha256

PROV_CONTEXT: Dict[str, Any] = {
    "prov": "http://www.w3.org/ns/prov#",
    "adam": "https://github.com/adamvangrover/adam/ns#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "prov:endedAtTime": {"@type": "xsd:dateTime"},
}


class AuditModelUsage(BaseModel):
    role: Literal["primary", "verifier", "deterministic_kernel"]
    api_model_id: str
    family: str
    tier: str


class AuditArtifact(BaseModel):
    uri: str
    sha256: str
    epistemic_class: str = "CALCULATED"


class AuditVerificationScores(BaseModel):
    analytical_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    epistemic_governance: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    actionability_pareto: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_dag_confidence: float = Field(..., ge=0.0, le=1.0)
    effective_autonomous_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class AuditRecord(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    context: Dict[str, Any] = Field(default_factory=lambda: dict(PROV_CONTEXT), alias="@context")
    type: Literal["prov:Activity"] = Field(default="prov:Activity", alias="@type")
    record_id: str = Field(default_factory=lambda: f"audit-{uuid.uuid4().hex[:12]}")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    afos_version: str = "v30.next"
    jsonlogic_version: str = "arbitration_decision_v30.1.2"
    prev_record_sha256: Optional[str] = None
    record_sha256: str = ""
    task_id: str
    workflow_id: Optional[str] = None
    state: str = "CLOSE"
    mode: str = "EXECUTE"
    layer0_status: Literal["PASS", "HOLD", "FAIL"]
    arbitration_decision: Literal["HARD_ABORT", "ESCALATE_HITL", "REPAIR_TO_H_CTX", "COMMIT_AUTO"]
    models_used: List[AuditModelUsage] = Field(default_factory=list)
    pdil_tools_invoked: List[str] = Field(default_factory=list)
    verification_scores: AuditVerificationScores
    artifacts_produced: List[AuditArtifact] = Field(default_factory=list)
    telemetry_header: Optional[str] = None

    def to_payload(self, *, include_hash: bool = True) -> Dict[str, Any]:
        data = self.model_dump(by_alias=True, exclude_none=False)
        if self.telemetry_header is None:
            data.pop("telemetry_header", None)
        scores = data.get("verification_scores")
        if isinstance(scores, dict):
            data["verification_scores"] = {k: v for k, v in scores.items() if v is not None}
        data["@id"] = f"adam:activity/{self.record_id}"
        data["prov:endedAtTime"] = self.timestamp
        data["prov:used"] = [
            {"@id": f"adam:ruleset/{self.jsonlogic_version}", "@type": "prov:Entity"},
            *[{"@id": f"adam:tool/{tool}", "@type": "prov:Entity"} for tool in self.pdil_tools_invoked],
        ]
        data["prov:wasAssociatedWith"] = (
            [
                {
                    "@id": f"adam:model/{m.api_model_id}",
                    "@type": "prov:SoftwareAgent",
                    "adam:role": m.role,
                }
                for m in self.models_used
            ]
            if self.models_used
            else [{"@id": "adam:harness_v3", "@type": "prov:SoftwareAgent"}]
        )
        data["prov:generated"] = [
            {"@id": a.uri, "@type": "prov:Entity", "adam:sha256": a.sha256}
            for a in self.artifacts_produced
        ]
        if not include_hash:
            data.pop("record_sha256", None)
        return data

    def compute_digest(self) -> str:
        return sha256(canonical_json(self.to_payload(include_hash=False)))

    def seal(self, prev_record_sha256: Optional[str] = None) -> "AuditRecord":
        updated = self.model_copy(update={"prev_record_sha256": prev_record_sha256})
        digest = updated.compute_digest()
        return updated.model_copy(update={"record_sha256": digest})


class AuditLedger:
    """Append-only, hash-chained JSONL ledger for Harness v3.0 PROV-O audit records."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._last_hash: Optional[str] = self._read_last_hash()

    def _read_last_hash(self) -> Optional[str]:
        if not self.path.is_file():
            return None
        last_line = ""
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    last_line = stripped
        if not last_line:
            return None
        doc = json.loads(last_line)
        return doc.get("record_sha256")

    @property
    def last_hash(self) -> Optional[str]:
        return self._last_hash

    def append(self, record: AuditRecord) -> AuditRecord:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sealed = record.seal(prev_record_sha256=self._last_hash)
        payload = sealed.to_payload(include_hash=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")
        self._last_hash = sealed.record_sha256
        return sealed

    def read_all(self) -> List[Dict[str, Any]]:
        if not self.path.is_file():
            return []
        records: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
        return records

    def verify_chain(self) -> bool:
        records = self.read_all()
        expected_prev: Optional[str] = None
        for doc in records:
            if doc.get("prev_record_sha256") != expected_prev:
                return False
            recorded = doc.get("record_sha256")
            check_doc = {k: v for k, v in doc.items() if k != "record_sha256"}
            if sha256(canonical_json(check_doc)) != recorded:
                return False
            expected_prev = recorded
        return True
