"""Pydantic data contracts and strict interaction templates (A: JSON, B: YAML)."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, Field


class GateStatus(str, Enum):
    AUTO_APPROVE = "AUTO_APPROVE"
    ASYNC_SAMPLE = "ASYNC_SAMPLE"
    ESCALATE_HITL = "ESCALATE_HITL"
    HARD_BLOCK = "HARD_BLOCK"


class RetrievedClaim(BaseModel):
    claim_id: str
    source_system: str
    document_id: str
    chunk_hash: str
    extracted_value: Decimal
    effective_date: datetime
    ingested_timestamp: datetime
    calibrated_confidence: float = Field(..., ge=0.0, le=1.0)
    currency: str = "USD"
    exact_quote: Optional[str] = None


class ConflictResult(BaseModel):
    conflict_detected: bool
    winning_claim: Optional[RetrievedClaim] = None
    resolution_rule: str
    discrepancy_delta: Decimal = Decimal("0.00")
    escalate_discrepancy: bool = False
    reconciliation_rounds: int = Field(default=1, ge=1, le=3)


class VerificationScores(BaseModel):
    producer_family: str
    verifier_family: str
    calibrated_confidence: float = Field(..., ge=0.0, le=1.0)
    citation_faithfulness: float = Field(..., ge=0.0, le=1.0)
    numeric_consistency: float = Field(..., ge=0.0, le=1.0)
    log_completeness: float = Field(default=1.0, ge=0.0, le=1.0)


class CitationRecord(BaseModel):
    statement_span: Tuple[int, int]
    source_id: str
    chunk_hash: str
    exact_quote: str


class OTelSpanContext(BaseModel):
    trace_id: str
    span_id: str
    service_name: str = "adam.regulatory.pipeline"
    attributes: Dict[str, Any] = Field(default_factory=dict)


class AuditRecord(BaseModel):
    trace_id: str
    timestamp_utc: str
    tenant_id: str
    jurisdiction: str
    policy_version: str
    cache_key: str
    conflict_result: ConflictResult
    verification: VerificationScores
    gate_status: GateStatus
    trigger_reason: str
    required_reviewer_role: Optional[str] = None
    prev_log_hash: str
    record_hash: str = ""
    otel: Optional[OTelSpanContext] = None


class RetrievalEnvelope(BaseModel):
    """Template A: Grounded Retrieval & Conflict Resolution Envelope (JSON)."""

    trace_id: str
    tenant_id: str
    policy_version: str
    task_type: str = "regulatory_audit_check"
    retrieved_claims: List[Dict[str, Any]]
    conflict_resolution: Dict[str, Any]

    @classmethod
    def from_resolution(
        cls,
        *,
        trace_id: str,
        tenant_id: str,
        policy_version: str,
        claims: List[RetrievedClaim],
        conflict: ConflictResult,
        authority_registry: Dict[str, int],
        task_type: str = "regulatory_audit_check",
    ) -> "RetrievalEnvelope":
        formatted_claims = [
            {
                "claim_id": c.claim_id,
                "source_system": c.source_system,
                "authority_tier": authority_registry.get(c.source_system, 99),
                "document_id": c.document_id,
                "chunk_hash": c.chunk_hash,
                "extracted_value": f"{c.extracted_value:,.2f} {c.currency}",
                "effective_date": c.effective_date.date().isoformat(),
            }
            for c in claims
        ]
        currency = claims[0].currency if claims else "USD"
        return cls(
            trace_id=trace_id,
            tenant_id=tenant_id,
            policy_version=policy_version,
            task_type=task_type,
            retrieved_claims=formatted_claims,
            conflict_resolution={
                "conflict_detected": conflict.conflict_detected,
                "winning_claim_id": conflict.winning_claim.claim_id if conflict.winning_claim else None,
                "resolution_rule": conflict.resolution_rule,
                "discrepancy_delta": f"{conflict.discrepancy_delta:,.2f} {currency}",
                "escalate_discrepancy": conflict.escalate_discrepancy,
            },
        )

    def to_template_json(self) -> str:
        return self.model_dump_json(indent=2)


class VerifierHandoffPayload(BaseModel):
    """Template B: Verifier & Human Gate Handoff Payload (YAML)."""

    trace_id: str
    producer_model: str
    verifier_model: str
    scores: VerificationScores
    citations: List[CitationRecord] = Field(default_factory=list)
    gate_status: GateStatus
    trigger_reason: str
    required_reviewer_role: Optional[str] = None

    def to_template_yaml(self) -> str:
        payload = {
            "verification_record": {
                "trace_id": self.trace_id,
                "producer_model": self.producer_model,
                "verifier_model": self.verifier_model,
                "scores": {
                    "calibrated_confidence": round(self.scores.calibrated_confidence, 4),
                    "citation_faithfulness": round(self.scores.citation_faithfulness, 4),
                    "numeric_consistency": round(self.scores.numeric_consistency, 4),
                    "log_completeness": round(self.scores.log_completeness, 4),
                },
                "citations": [
                    {
                        "statement_span": list(c.statement_span),
                        "source_id": c.source_id,
                        "chunk_hash": c.chunk_hash,
                        "exact_quote": c.exact_quote,
                    }
                    for c in self.citations
                ],
                "gate_decision": {
                    "status": self.gate_status.value,
                    "trigger_reason": self.trigger_reason,
                    "required_reviewer_role": self.required_reviewer_role,
                },
            }
        }
        return yaml.safe_dump(payload, sort_keys=False)


class HITLReviewDecision(BaseModel):
    """Signed RBAC reviewer sign-off record from the forced-diff HITL UI."""

    trace_id: str
    reviewer_id: str
    reviewer_role: str
    decision: Literal["APPROVE", "OVERRIDE_WITH_REASON", "REJECT"]
    override_reason_code: Optional[str] = None
    rationale: str = Field(..., min_length=1)
    inspected_golden_source: bool = True
    decided_at_utc: str
