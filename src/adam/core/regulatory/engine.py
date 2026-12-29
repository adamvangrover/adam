"""Deterministic-first 5-stage regulatory & audit agentic pipeline core."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from src.adam.core.regulatory.cache import ComplianceIsolatedCache, build_composite_cache_key
from src.adam.core.regulatory.models import (
    AuditRecord,
    CitationRecord,
    ConflictResult,
    GateStatus,
    RetrievalEnvelope,
    RetrievedClaim,
    VerificationScores,
    VerifierHandoffPayload,
)
from src.adam.core.regulatory.worm_audit import WORMAuditLogger

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_REGISTRY_PATH = REPO_ROOT / "config" / "authority_registry.yaml"

DEFAULT_AUTHORITY_REGISTRY: Dict[str, int] = {
    "ERP_CORE_LEDGER": 1,
    "REG_FILING_SYSTEM": 1,
    "REG_REPORTING_CACHE": 2,
    "BILLING_DB": 3,
    "CRM_SYSTEM": 4,
}


def load_policy_config(path: str | Path = DEFAULT_REGISTRY_PATH) -> Dict[str, Any]:
    """Load versioned authority registry and HITL policy thresholds from YAML."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        return {"authority_registry": dict(DEFAULT_AUTHORITY_REGISTRY)}
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return {"authority_registry": dict(DEFAULT_AUTHORITY_REGISTRY)}
    return data


def load_authority_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> Dict[str, int]:
    """Return the versioned system-of-record authority hierarchy."""
    cfg = load_policy_config(path)
    raw = cfg.get("authority_registry") or DEFAULT_AUTHORITY_REGISTRY
    return {str(k): int(v) for k, v in raw.items()}


AUTHORITY_REGISTRY: Dict[str, int] = load_authority_registry()


def resolve_conflicts(
    claims: List[RetrievedClaim],
    materiality_threshold: Decimal = Decimal("10000.00"),
    confidence_diff_threshold: float = 0.15,
    authority_registry: Optional[Dict[str, int]] = None,
    reconciliation_rounds: int = 1,
    max_reconciliation_rounds: int = 3,
) -> ConflictResult:
    """Resolve multi-system claim conflicts using the strict 4-priority hierarchy."""
    if not claims:
        return ConflictResult(
            conflict_detected=True,
            resolution_rule="MISSING_GOLDEN_SOURCE",
            escalate_discrepancy=True,
            reconciliation_rounds=min(max(reconciliation_rounds, 1), max_reconciliation_rounds),
        )

    if len({c.currency for c in claims}) > 1:
        return ConflictResult(
            conflict_detected=True,
            winning_claim=None,
            resolution_rule="CURRENCY_MISMATCH",
            escalate_discrepancy=True,
            reconciliation_rounds=min(max(reconciliation_rounds, 1), max_reconciliation_rounds),
        )

    if len({c.extracted_value for c in claims}) == 1:
        return ConflictResult(
            conflict_detected=False,
            winning_claim=claims[0],
            resolution_rule="CONSENSUS",
            reconciliation_rounds=min(max(reconciliation_rounds, 1), max_reconciliation_rounds),
        )

    values = [c.extracted_value for c in claims]
    delta = max(values) - min(values)
    escalate = delta >= materiality_threshold

    if reconciliation_rounds > max_reconciliation_rounds:
        return ConflictResult(
            conflict_detected=True,
            winning_claim=None,
            resolution_rule="DEADLOCK_ESCALATION",
            discrepancy_delta=delta,
            escalate_discrepancy=True,
            reconciliation_rounds=max_reconciliation_rounds,
        )

    registry = authority_registry if authority_registry is not None else AUTHORITY_REGISTRY
    ranked = sorted(
        claims,
        key=lambda c: (
            registry.get(c.source_system, 99),
            -c.effective_date.timestamp(),
            -c.calibrated_confidence,
        ),
    )
    top = ranked[0]
    runner_up = next(c for c in ranked[1:] if c.extracted_value != top.extracted_value)
    top_tier = registry.get(top.source_system, 99)
    runner_tier = registry.get(runner_up.source_system, 99)

    if top_tier < runner_tier:
        return ConflictResult(
            conflict_detected=True,
            winning_claim=top,
            resolution_rule="AUTHORITY_TIER_OVERRIDE",
            discrepancy_delta=delta,
            escalate_discrepancy=escalate,
            reconciliation_rounds=reconciliation_rounds,
        )
    if top.effective_date > runner_up.effective_date:
        return ConflictResult(
            conflict_detected=True,
            winning_claim=top,
            resolution_rule="BITEMPORAL_PRECEDENCE",
            discrepancy_delta=delta,
            escalate_discrepancy=escalate,
            reconciliation_rounds=reconciliation_rounds,
        )
    if (top.calibrated_confidence - runner_up.calibrated_confidence) > confidence_diff_threshold:
        return ConflictResult(
            conflict_detected=True,
            winning_claim=top,
            resolution_rule="CONFIDENCE_DIFFERENTIAL",
            discrepancy_delta=delta,
            escalate_discrepancy=escalate,
            reconciliation_rounds=reconciliation_rounds,
        )

    return ConflictResult(
        conflict_detected=True,
        winning_claim=None,
        resolution_rule="DEADLOCK_ESCALATION",
        discrepancy_delta=delta,
        escalate_discrepancy=True,
        reconciliation_rounds=min(reconciliation_rounds, max_reconciliation_rounds),
    )


def verify_citations(
    citations: Sequence[CitationRecord],
    retrieved_claims: Sequence[RetrievedClaim],
) -> Tuple[float, List[str]]:
    """Deterministically verify 100% claim-to-chunk_hash citation binding."""
    if not citations:
        return 0.0, ["NO_CITATIONS_PROVIDED"]
    by_doc = {(c.document_id, c.chunk_hash): c for c in retrieved_claims}
    mismatches: List[str] = []
    matched = 0
    for cit in citations:
        claim = by_doc.get((cit.source_id, cit.chunk_hash))
        if claim is None:
            mismatches.append(f"CHUNK_HASH_MISMATCH:{cit.source_id}:{cit.chunk_hash}")
            continue
        if claim.exact_quote is not None and cit.exact_quote != claim.exact_quote:
            mismatches.append(f"QUOTE_MISMATCH:{cit.source_id}")
            continue
        matched += 1
    return matched / len(citations), mismatches


def evaluate_gate(
    conflict: ConflictResult,
    scores: VerificationScores,
    is_write_or_filing: bool = False,
    is_external_regulatory: bool = True,
    *,
    auto_approve_threshold: float = 0.99,
    async_sample_threshold: float = 0.95,
) -> Tuple[GateStatus, str, Optional[str]]:
    """Fail-closed HITL routing gate enforcing SR 11-7 and 99%+ effective accuracy."""
    if scores.producer_family == scores.verifier_family:
        return GateStatus.HARD_BLOCK, "VERIFIER_INDEPENDENCE_VIOLATION", "MODEL_RISK_OFFICER"
    if conflict.winning_claim is None:
        return GateStatus.HARD_BLOCK, conflict.resolution_rule, "SENIOR_COMPLIANCE_OFFICER"
    if scores.citation_faithfulness < 1.0 or scores.numeric_consistency < 1.0:
        return (
            GateStatus.HARD_BLOCK,
            "CITATION_OR_NUMERIC_VERIFICATION_FAILED",
            "SENIOR_COMPLIANCE_OFFICER",
        )
    if is_write_or_filing:
        return (
            GateStatus.ESCALATE_HITL,
            "WRITE_OR_REGULATORY_FILING_ACTION",
            "SENIOR_COMPLIANCE_OFFICER",
        )
    if conflict.escalate_discrepancy:
        return (
            GateStatus.ESCALATE_HITL,
            "CONFLICT_DELTA_EXCEEDS_MATERIALITY",
            "SENIOR_COMPLIANCE_OFFICER",
        )
    if is_external_regulatory and scores.calibrated_confidence < auto_approve_threshold:
        return GateStatus.ESCALATE_HITL, "CONFIDENCE_BELOW_99_THRESHOLD", "COMPLIANCE_ANALYST"
    if (
        not is_external_regulatory
        and async_sample_threshold <= scores.calibrated_confidence < auto_approve_threshold
    ):
        return GateStatus.ASYNC_SAMPLE, "BLUE_TIER_DRIFT_SAMPLING", None
    if scores.calibrated_confidence >= auto_approve_threshold:
        return GateStatus.AUTO_APPROVE, "ALL_CONTROLS_PASSED", None
    return GateStatus.ESCALATE_HITL, "DEFAULT_FAIL_CLOSED_ESCALATION", "COMPLIANCE_ANALYST"


class RegulatoryPipeline:
    """Five-stage deterministic-first regulatory & audit agentic pipeline."""

    def __init__(
        self,
        *,
        audit_logger: WORMAuditLogger,
        cache: Optional[ComplianceIsolatedCache] = None,
        policy_path: str | Path = DEFAULT_REGISTRY_PATH,
    ) -> None:
        self.policy = load_policy_config(policy_path)
        self.authority_registry = {
            str(k): int(v)
            for k, v in (self.policy.get("authority_registry") or DEFAULT_AUTHORITY_REGISTRY).items()
        }
        cr_cfg = self.policy.get("conflict_resolution") or {}
        self.materiality_threshold = Decimal(str(cr_cfg.get("materiality_threshold_usd", "10000.00")))
        self.confidence_diff_threshold = float(cr_cfg.get("confidence_diff_threshold", 0.15))
        self.max_reconciliation_rounds = int(cr_cfg.get("max_reconciliation_rounds", 3))
        hitl_cfg = self.policy.get("hitl_routing") or {}
        self.auto_approve_threshold = float(hitl_cfg.get("auto_approve_min_confidence", 0.99))
        self.async_sample_threshold = float(hitl_cfg.get("async_sample_min_confidence", 0.95))
        cache_cfg = self.policy.get("caching") or {}
        self.cache = cache or ComplianceIsolatedCache(
            default_ttl_seconds=float(cache_cfg.get("default_ttl_seconds", 300)),
            negative_ttl_seconds=float(cache_cfg.get("negative_cache_ttl_seconds", 60)),
        )
        self.audit_logger = audit_logger

    def _build_review_artifacts(
        self,
        *,
        trace_id: str,
        tenant_id: str,
        jurisdiction: str,
        policy_version: str,
        claims: List[RetrievedClaim],
        conflict: ConflictResult,
        effective_scores: VerificationScores,
        citations: List[CitationRecord],
        gate_status: GateStatus,
        trigger_reason: str,
        reviewer_role: Optional[str],
    ) -> Dict[str, str]:
        envelope = RetrievalEnvelope.from_resolution(
            trace_id=trace_id,
            tenant_id=tenant_id,
            policy_version=policy_version,
            claims=claims,
            conflict=conflict,
            authority_registry=self.authority_registry,
        )
        handoff = VerifierHandoffPayload(
            trace_id=trace_id,
            producer_model=effective_scores.producer_family,
            verifier_model=effective_scores.verifier_family,
            scores=effective_scores,
            citations=citations,
            gate_status=gate_status,
            trigger_reason=trigger_reason,
            required_reviewer_role=reviewer_role,
        )
        hitl_packet = {
            **envelope.model_dump(),
            "jurisdiction": jurisdiction,
            "producer_model": effective_scores.producer_family,
            "verifier_model": effective_scores.verifier_family,
            "scores": effective_scores.model_dump(),
            "citations": [
                {
                    "statement_span": list(c.statement_span),
                    "source_id": c.source_id,
                    "chunk_hash": c.chunk_hash,
                    "exact_quote": c.exact_quote,
                }
                for c in citations
            ],
            "gate_decision": {
                "status": gate_status.value,
                "trigger_reason": trigger_reason,
                "required_reviewer_role": reviewer_role,
            },
        }
        return {
            "template_a_json": envelope.to_template_json(),
            "template_b_yaml": handoff.to_template_yaml(),
            "hitl_packet_json": json.dumps(hitl_packet, indent=2),
        }

    def execute(
        self,
        *,
        trace_id: str,
        tenant_id: str,
        jurisdiction: str,
        policy_version: str,
        normalized_intent: str,
        active_golden_source_hash: str,
        claims: List[RetrievedClaim],
        scores: VerificationScores,
        citations: Optional[List[CitationRecord]] = None,
        is_write_or_filing: bool = False,
        is_external_regulatory: bool = True,
        reconciliation_rounds: int = 1,
    ) -> Dict[str, Any]:
        """Run all 5 pipeline stages and commit a hash-chained WORM audit record."""
        cache_key = build_composite_cache_key(
            tenant_id=tenant_id,
            jurisdiction=jurisdiction,
            policy_version=policy_version,
            normalized_intent=normalized_intent,
            active_golden_source_hash=active_golden_source_hash,
        )

        evidence_fingerprint = {
            "claims": sorted(
                (
                    c.claim_id,
                    c.source_system,
                    c.document_id,
                    c.chunk_hash,
                    str(c.extracted_value),
                    c.currency,
                    c.effective_date.isoformat(),
                    c.calibrated_confidence,
                    c.exact_quote is not None,
                    c.exact_quote or "",
                )
                for c in claims
            ),
            "citations": (
                None
                if citations is None
                else [
                    (list(cit.statement_span), cit.source_id, cit.chunk_hash, cit.exact_quote)
                    for cit in citations
                ]
            ),
            "scores": scores.model_dump(mode="json"),
            "is_external_regulatory": is_external_regulatory,
            "reconciliation_rounds": reconciliation_rounds,
        }
        evidence_hash = hashlib.sha256(
            json.dumps(evidence_fingerprint, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        cached = None if is_write_or_filing else self.cache.get(cache_key)
        if cached is not None and cached.value.get("_evidence_hash") == evidence_hash:
            cached_data = cached.value
            conflict = cached_data["conflict_result"]
            effective_scores = cached_data["verification"]
            gate_status = cached_data["gate_status"]
            trigger_reason = cached_data["trigger_reason"]
            reviewer_role = cached_data["required_reviewer_role"]
            cached_claims = cached_data["claims"]
            cached_citations = cached_data["citations"]
            hit_record = self.audit_logger.append(
                AuditRecord(
                    trace_id=trace_id,
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    tenant_id=tenant_id,
                    jurisdiction=jurisdiction,
                    policy_version=policy_version,
                    cache_key=cache_key,
                    conflict_result=conflict,
                    verification=effective_scores,
                    gate_status=gate_status,
                    trigger_reason=trigger_reason,
                    required_reviewer_role=reviewer_role,
                    prev_log_hash=self.audit_logger.last_hash,
                )
            )
            artifacts = self._build_review_artifacts(
                trace_id=trace_id,
                tenant_id=tenant_id,
                jurisdiction=jurisdiction,
                policy_version=policy_version,
                claims=cached_claims,
                conflict=conflict,
                effective_scores=effective_scores,
                citations=cached_citations,
                gate_status=gate_status,
                trigger_reason=trigger_reason,
                reviewer_role=reviewer_role,
            )
            return {
                "cache_hit": True,
                "is_negative_cache": cached.is_negative,
                "cache_key": cache_key,
                "conflict_result": conflict,
                "gate_status": gate_status,
                "trigger_reason": trigger_reason,
                "required_reviewer_role": reviewer_role,
                "audit_record": hit_record,
                **artifacts,
            }

        conflict = resolve_conflicts(
            claims,
            materiality_threshold=self.materiality_threshold,
            confidence_diff_threshold=self.confidence_diff_threshold,
            authority_registry=self.authority_registry,
            reconciliation_rounds=reconciliation_rounds,
            max_reconciliation_rounds=self.max_reconciliation_rounds,
        )

        effective_scores = scores
        if citations is not None:
            cit_score, _ = verify_citations(citations, claims)
            effective_scores = scores.model_copy(
                update={"citation_faithfulness": min(scores.citation_faithfulness, cit_score)}
            )

        gate_status, trigger_reason, reviewer_role = evaluate_gate(
            conflict,
            effective_scores,
            is_write_or_filing=is_write_or_filing,
            is_external_regulatory=is_external_regulatory,
            auto_approve_threshold=self.auto_approve_threshold,
            async_sample_threshold=self.async_sample_threshold,
        )

        normalized_claims = list(claims)
        normalized_citations = list(citations or [])
        artifacts = self._build_review_artifacts(
            trace_id=trace_id,
            tenant_id=tenant_id,
            jurisdiction=jurisdiction,
            policy_version=policy_version,
            claims=normalized_claims,
            conflict=conflict,
            effective_scores=effective_scores,
            citations=normalized_citations,
            gate_status=gate_status,
            trigger_reason=trigger_reason,
            reviewer_role=reviewer_role,
        )

        record = AuditRecord(
            trace_id=trace_id,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            tenant_id=tenant_id,
            jurisdiction=jurisdiction,
            policy_version=policy_version,
            cache_key=cache_key,
            conflict_result=conflict,
            verification=effective_scores,
            gate_status=gate_status,
            trigger_reason=trigger_reason,
            required_reviewer_role=reviewer_role,
            prev_log_hash=self.audit_logger.last_hash,
        )
        sealed = self.audit_logger.append(record)

        result = {
            "cache_hit": False,
            "is_negative_cache": False,
            "cache_key": cache_key,
            "conflict_result": conflict,
            "gate_status": gate_status,
            "trigger_reason": trigger_reason,
            "required_reviewer_role": reviewer_role,
            "audit_record": sealed,
            **artifacts,
        }

        sources = {c.source_system for c in normalized_claims}
        cacheable_payload = {
            "_evidence_hash": evidence_hash,
            "conflict_result": conflict,
            "verification": effective_scores,
            "gate_status": gate_status,
            "trigger_reason": trigger_reason,
            "required_reviewer_role": reviewer_role,
            "claims": normalized_claims,
            "citations": normalized_citations,
        }
        if gate_status == GateStatus.AUTO_APPROVE:
            self.cache.set(
                cache_key,
                cacheable_payload,
                tenant_id=tenant_id,
                policy_version=policy_version,
                source_systems=sources,
            )
        elif conflict.resolution_rule == "MISSING_GOLDEN_SOURCE":
            self.cache.set_negative(
                cache_key,
                reason="MISSING_GOLDEN_SOURCE",
                tenant_id=tenant_id,
                policy_version=policy_version,
                source_systems=sources,
                payload=cacheable_payload,
            )

        return result


def hash_golden_source_snapshot(source_digests: Dict[str, str]) -> str:
    """Compute a deterministic active_golden_source_hash from per-system digests."""
    canonical = "|".join(f"{k}={source_digests[k]}" for k in sorted(source_digests))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
