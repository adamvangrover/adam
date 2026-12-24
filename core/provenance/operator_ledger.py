"""Hash-chained W3C PROV-O JSONL ledger for human OperatorDecision records (ADR-005).

Enforces Constitution Part II: human approval (``APPROVE`` / ``PROMOTE_RULE``)
cannot override a Layer 0 ``FAIL``.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.provenance.audit_ledger import PROV_CONTEXT
from core.provenance.ledger import canonical_json, sha256

OperatorAction = Literal["APPROVE", "REJECT", "EDIT_WITH_REASON", "REQUEST_REPAIR", "PROMOTE_RULE"]
FailureTag = Literal["EVG", "FIN", "DEC", "AUTH", "CAL", "ADV", "UX"]
Layer0Status = Literal["PASS", "HOLD", "FAIL"]

FAIL_BLOCKED_ACTIONS = frozenset({"APPROVE", "PROMOTE_RULE"})
RATIONALE_REQUIRED_ACTIONS = frozenset({"REJECT", "EDIT_WITH_REASON"})


def allowed_actions_for_status(layer0_status: Layer0Status) -> List[OperatorAction]:
    if layer0_status == "FAIL":
        return ["REJECT", "REQUEST_REPAIR"]
    return ["APPROVE", "REJECT", "EDIT_WITH_REASON", "REQUEST_REPAIR", "PROMOTE_RULE"]


class OperatorDecision(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    context: Dict[str, Any] = Field(default_factory=lambda: dict(PROV_CONTEXT), alias="@context")
    type: Literal["prov:Activity"] = Field(default="prov:Activity", alias="@type")
    decision_id: str = Field(default_factory=lambda: f"opdec-{uuid.uuid4().hex[:12]}")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    audit_record_id: Optional[str] = None
    audit_record_sha256: str = Field(..., pattern=r"^sha256:[a-f0-9]{64}$")
    task_id: str = Field(..., min_length=1)
    operator_id: str = Field(..., min_length=1)
    action: OperatorAction
    rationale: str = ""
    failure_tags: List[FailureTag] = Field(default_factory=list)
    layer0_status_at_review: Layer0Status
    prev_decision_sha256: Optional[str] = None
    decision_sha256: str = ""

    @model_validator(mode="after")
    def _enforce_constitutional_invariants(self) -> "OperatorDecision":
        if self.layer0_status_at_review == "FAIL" and self.action in FAIL_BLOCKED_ACTIONS:
            raise ValueError(
                f"Action {self.action!r} is forbidden when layer0_status_at_review is 'FAIL' "
                "(Constitution Part II: human approval cannot override Layer 0 FAIL)."
            )
        if self.action in RATIONALE_REQUIRED_ACTIONS and not self.rationale.strip():
            raise ValueError(f"Action {self.action!r} requires a non-empty rationale.")
        return self

    def to_payload(self, *, include_hash: bool = True) -> Dict[str, Any]:
        data = self.model_dump(by_alias=True, exclude_none=False)
        data["@id"] = f"adam:operator_decision/{self.decision_id}"
        data["prov:endedAtTime"] = self.timestamp
        audit_target = (
            f"adam:activity/{self.audit_record_id}"
            if self.audit_record_id
            else f"adam:activity/{self.audit_record_sha256}"
        )
        data["prov:used"] = [
            {
                "@id": audit_target,
                "@type": "prov:Entity",
                "adam:sha256": self.audit_record_sha256,
            }
        ]
        data["prov:wasAssociatedWith"] = [
            {
                "@id": f"adam:operator/{self.operator_id}",
                "@type": "prov:Person",
                "adam:role": "tier2_operator",
            }
        ]
        if not include_hash:
            data.pop("decision_sha256", None)
        return data

    def compute_digest(self) -> str:
        return sha256(canonical_json(self.to_payload(include_hash=False)))

    def seal(self, prev_decision_sha256: Optional[str] = None) -> "OperatorDecision":
        updated = self.model_copy(update={"prev_decision_sha256": prev_decision_sha256})
        digest = updated.compute_digest()
        return updated.model_copy(update={"decision_sha256": digest})


class OperatorLedger:
    """Append-only, hash-chained JSONL ledger for ADR-005 OperatorDecision records."""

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
        return json.loads(last_line).get("decision_sha256")

    @property
    def last_hash(self) -> Optional[str]:
        return self._last_hash

    def append(self, decision: OperatorDecision) -> OperatorDecision:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sealed = decision.seal(prev_decision_sha256=self._last_hash)
        payload = sealed.to_payload(include_hash=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")
        self._last_hash = sealed.decision_sha256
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
            if doc.get("prev_decision_sha256") != expected_prev:
                return False
            recorded = doc.get("decision_sha256")
            check_doc = {k: v for k, v in doc.items() if k != "decision_sha256"}
            if sha256(canonical_json(check_doc)) != recorded:
                return False
            expected_prev = recorded
        return True

    def build_hitl_queue(self, audit_records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Join Harness v3.0 AuditRecords requiring review against recorded OperatorDecisions."""
        by_audit_hash = {
            doc["audit_record_sha256"]: doc for doc in self.read_all() if doc.get("audit_record_sha256")
        }
        queue: List[Dict[str, Any]] = []
        for rec in audit_records:
            decision_type = rec.get("arbitration_decision")
            l0 = rec.get("layer0_status", "HOLD")
            mode = rec.get("mode", "EXECUTE")
            needs_review = (
                decision_type in {"ESCALATE_HITL", "HARD_ABORT"}
                or l0 in {"HOLD", "FAIL"}
                or mode == "HYBRID"
            )
            if not needs_review:
                continue
            audit_hash = rec.get("record_sha256", "")
            resolved = by_audit_hash.get(audit_hash)
            queue.append(
                {
                    "task_id": rec.get("task_id"),
                    "audit_record_id": rec.get("record_id"),
                    "audit_record_sha256": audit_hash,
                    "mode": mode,
                    "layer0_status": l0,
                    "arbitration_decision": decision_type,
                    "telemetry_header": rec.get("telemetry_header"),
                    "allowed_actions": allowed_actions_for_status(l0),
                    "status": "RESOLVED" if resolved else "PENDING",
                    "resolution": (
                        {
                            "decision_id": resolved.get("decision_id"),
                            "action": resolved.get("action"),
                            "operator_id": resolved.get("operator_id"),
                            "decision_sha256": resolved.get("decision_sha256"),
                        }
                        if resolved
                        else None
                    ),
                }
            )
        return queue
