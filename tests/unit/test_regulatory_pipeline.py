"""Unit tests for the deterministic-first regulatory & audit agentic pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import yaml

from src.adam.core.regulatory import (
    AUTHORITY_REGISTRY,
    AuditRecord,
    AzureImmutableBlobBackend,
    CitationRecord,
    ComplianceIsolatedCache,
    GateStatus,
    IsotonicCalibrator,
    PlattCalibrator,
    RegulatoryPipeline,
    RetrievedClaim,
    S3ObjectLockBackend,
    VerificationScores,
    WORMAuditLogger,
    build_composite_cache_key,
    compute_ece,
    evaluate_gate,
    resolve_conflicts,
    verify_citations,
)


def _claim(
    *,
    claim_id: str = "clm_01",
    source_system: str = "ERP_CORE_LEDGER",
    doc_id: str = "doc_gl_2026_q4",
    chunk_hash: str = "sha256:4f8a000000000001",
    value: str = "4250000.00",
    eff: str = "2026-12-01T00:00:00+00:00",
    ingested: str = "2026-12-02T00:00:00+00:00",
    confidence: float = 0.994,
    quote: str = "Q4 Reserve Balance: $4,250,000.00",
) -> RetrievedClaim:
    return RetrievedClaim(
        claim_id=claim_id,
        source_system=source_system,
        document_id=doc_id,
        chunk_hash=chunk_hash,
        extracted_value=Decimal(value),
        effective_date=datetime.fromisoformat(eff),
        ingested_timestamp=datetime.fromisoformat(ingested),
        calibrated_confidence=confidence,
        exact_quote=quote,
    )


def test_authority_registry_loaded_from_yaml():
    assert AUTHORITY_REGISTRY["ERP_CORE_LEDGER"] == 1
    assert AUTHORITY_REGISTRY["REG_FILING_SYSTEM"] == 1
    assert AUTHORITY_REGISTRY["REG_REPORTING_CACHE"] == 2
    assert AUTHORITY_REGISTRY["BILLING_DB"] == 3
    assert AUTHORITY_REGISTRY["CRM_SYSTEM"] == 4


def test_composite_cache_key_isolation_and_webhook_invalidation():
    k1 = build_composite_cache_key("org_1", "US-OCC", "2026.4", "q4_reserve", "abc")
    k2 = build_composite_cache_key("org_2", "US-OCC", "2026.4", "q4_reserve", "abc")
    k3 = build_composite_cache_key("org_1", "EU-EBA", "2026.4", "q4_reserve", "abc")
    assert len(k1) == 64
    assert len({k1, k2, k3}) == 3

    now = [100.0]
    cache = ComplianceIsolatedCache(default_ttl_seconds=300, negative_ttl_seconds=30, clock=lambda: now[0])
    cache.set(k1, {"ok": True}, tenant_id="org_1", policy_version="2026.4", source_systems={"ERP_CORE_LEDGER"})
    cache.set_negative(k2, "MISSING_GOLDEN_SOURCE", tenant_id="org_2", policy_version="2026.4", source_systems={"CRM_SYSTEM"})

    assert cache.get(k1) is not None
    assert cache.get(k2) is not None and cache.get(k2).is_negative is True

    # Negative cache expires after 30s, positive remains
    now[0] = 135.0
    assert cache.get(k2) is None
    assert cache.get(k1) is not None

    # Webhook invalidation purges entries linked to ERP_CORE_LEDGER
    purged = cache.handle_golden_source_webhook(source_system="ERP_CORE_LEDGER")
    assert purged == 1
    assert cache.get(k1) is None


def test_conflict_resolution_strict_4_priority_hierarchy():
    # Empty -> MISSING_GOLDEN_SOURCE
    empty_res = resolve_conflicts([])
    assert empty_res.resolution_rule == "MISSING_GOLDEN_SOURCE"
    assert empty_res.winning_claim is None

    # Consensus
    c_a = _claim(claim_id="c1", value="100.00")
    c_b = _claim(claim_id="c2", source_system="REG_REPORTING_CACHE", value="100.00")
    cons = resolve_conflicts([c_a, c_b])
    assert cons.conflict_detected is False
    assert cons.resolution_rule == "CONSENSUS"

    # Priority 1: Authority Tier Override (material delta >= 10000)
    c1 = _claim(claim_id="clm_01", source_system="ERP_CORE_LEDGER", value="4250000.00")
    c2 = _claim(claim_id="clm_02", source_system="REG_REPORTING_CACHE", value="4210000.00")
    p1 = resolve_conflicts([c1, c2])
    assert p1.resolution_rule == "AUTHORITY_TIER_OVERRIDE"
    assert p1.winning_claim.claim_id == "clm_01"
    assert p1.discrepancy_delta == Decimal("40000.00")
    assert p1.escalate_discrepancy is True

    # Priority 2: Bitemporal Precedence (same tier, newer effective_date)
    bt_new = _claim(claim_id="bt1", source_system="ERP_CORE_LEDGER", value="500000.00", eff="2026-12-10T00:00:00+00:00")
    bt_old = _claim(claim_id="bt2", source_system="REG_FILING_SYSTEM", value="499000.00", eff="2026-12-01T00:00:00+00:00")
    p2 = resolve_conflicts([bt_old, bt_new])
    assert p2.resolution_rule == "BITEMPORAL_PRECEDENCE"
    assert p2.winning_claim.claim_id == "bt1"
    assert p2.escalate_discrepancy is False

    # Priority 3: Confidence Differential (> 0.15)
    cd_hi = _claim(claim_id="cd1", source_system="ERP_CORE_LEDGER", value="500000.00", confidence=0.99)
    cd_lo = _claim(claim_id="cd2", source_system="REG_FILING_SYSTEM", value="499500.00", confidence=0.75)
    p3 = resolve_conflicts([cd_lo, cd_hi])
    assert p3.resolution_rule == "CONFIDENCE_DIFFERENTIAL"
    assert p3.winning_claim.claim_id == "cd1"

    # Priority 4: Deadlock Escalation (diff <= 0.15)
    dl_a = _claim(claim_id="dl1", source_system="ERP_CORE_LEDGER", value="500000.00", confidence=0.90)
    dl_b = _claim(claim_id="dl2", source_system="REG_FILING_SYSTEM", value="499500.00", confidence=0.85)
    p4 = resolve_conflicts([dl_a, dl_b])
    assert p4.resolution_rule == "DEADLOCK_ESCALATION"
    assert p4.winning_claim is None
    assert p4.escalate_discrepancy is True


def test_evaluate_gate_routing_matrix():
    ok_conflict = resolve_conflicts([_claim()])
    good_scores = VerificationScores(
        producer_family="anthropic",
        verifier_family="openai",
        calibrated_confidence=0.994,
        citation_faithfulness=1.0,
        numeric_consistency=1.0,
    )

    # Verifier independence violation
    same_family = good_scores.model_copy(update={"verifier_family": "anthropic"})
    assert evaluate_gate(ok_conflict, same_family) == (
        GateStatus.HARD_BLOCK,
        "VERIFIER_INDEPENDENCE_VIOLATION",
        "MODEL_RISK_OFFICER",
    )

    # Citation / numeric failure
    bad_cit = good_scores.model_copy(update={"citation_faithfulness": 0.9})
    assert evaluate_gate(ok_conflict, bad_cit)[0] == GateStatus.HARD_BLOCK

    # Write / filing action
    assert evaluate_gate(ok_conflict, good_scores, is_write_or_filing=True) == (
        GateStatus.ESCALATE_HITL,
        "WRITE_OR_REGULATORY_FILING_ACTION",
        "SENIOR_COMPLIANCE_OFFICER",
    )

    # Blue tier internal async sample
    blue_scores = good_scores.model_copy(update={"calibrated_confidence": 0.97})
    assert evaluate_gate(ok_conflict, blue_scores, is_external_regulatory=False) == (
        GateStatus.ASYNC_SAMPLE,
        "BLUE_TIER_DRIFT_SAMPLING",
        None,
    )

    # External < 0.99 -> ESCALATE_HITL
    assert evaluate_gate(ok_conflict, blue_scores, is_external_regulatory=True) == (
        GateStatus.ESCALATE_HITL,
        "CONFIDENCE_BELOW_99_THRESHOLD",
        "COMPLIANCE_ANALYST",
    )

    # Green tier AUTO_APPROVE
    assert evaluate_gate(ok_conflict, good_scores) == (
        GateStatus.AUTO_APPROVE,
        "ALL_CONTROLS_PASSED",
        None,
    )


def test_pipeline_templates_worm_chain_and_cloud_backends(tmp_path: Path):
    log_path = tmp_path / "worm.jsonl"
    mock_s3 = MagicMock()
    mock_azure_blob = MagicMock()
    mock_azure_container = MagicMock()
    mock_azure_container.get_blob_client.return_value = mock_azure_blob

    s3_backend = S3ObjectLockBackend(bucket="audit-worm-bucket", s3_client=mock_s3)
    az_backend = AzureImmutableBlobBackend(container_name="audit-worm", container_client=mock_azure_container)

    from src.adam.core.regulatory.worm_audit import LocalJSONLWORMBackend

    logger = WORMAuditLogger(
        log_path,
        backends=[LocalJSONLWORMBackend(log_path), s3_backend, az_backend],
    )
    pipeline = RegulatoryPipeline(audit_logger=logger)

    c1 = _claim(claim_id="clm_01", source_system="ERP_CORE_LEDGER", value="4250000.00")
    c2 = _claim(claim_id="clm_02", source_system="REG_REPORTING_CACHE", value="4210000.00")
    citations = [
        CitationRecord(
            statement_span=(0, 33),
            source_id="doc_gl_2026_q4",
            chunk_hash=c1.chunk_hash,
            exact_quote=c1.exact_quote or "",
        )
    ]
    scores = VerificationScores(
        producer_family="model_family_A",
        verifier_family="model_family_B",
        calibrated_confidence=0.994,
        citation_faithfulness=1.0,
        numeric_consistency=1.0,
    )

    res = pipeline.execute(
        trace_id="trc_98a7f6c5",
        tenant_id="org_fin_01",
        jurisdiction="US-OCC",
        policy_version="2026.4",
        normalized_intent="q4_reserve_balance",
        active_golden_source_hash="f" * 64,
        claims=[c1, c2],
        scores=scores,
        citations=citations,
    )

    assert res["gate_status"] == GateStatus.ESCALATE_HITL
    assert res["trigger_reason"] == "CONFLICT_DELTA_EXCEEDS_MATERIALITY"
    assert res["required_reviewer_role"] == "SENIOR_COMPLIANCE_OFFICER"

    # Verify Template A JSON and Template B YAML structure
    tpl_a = json.loads(res["template_a_json"])
    assert tpl_a["conflict_resolution"]["winning_claim_id"] == "clm_01"
    assert tpl_a["conflict_resolution"]["discrepancy_delta"] == "40,000.00 USD"

    tpl_b = yaml.safe_load(res["template_b_yaml"])
    assert tpl_b["verification_record"]["gate_decision"]["status"] == "ESCALATE_HITL"
    assert tpl_b["verification_record"]["citations"][0]["chunk_hash"] == c1.chunk_hash

    # Verify WORM local hash chain + OTel completeness + S3/Azure calls
    ok, errs = WORMAuditLogger.verify_chain(log_path)
    assert ok and errs == []
    assert WORMAuditLogger.check_otel_completeness(res["audit_record"]) is True
    assert mock_s3.put_object.call_count == 1
    assert mock_s3.put_object.call_args.kwargs["ObjectLockMode"] == "COMPLIANCE"
    assert mock_azure_blob.upload_blob.call_count == 1
    assert mock_azure_blob.upload_blob.call_args.kwargs["overwrite"] is False

    # Verify tampered chain is detected
    lines = log_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["trigger_reason"] = "TAMPERED"
    log_path.write_text(json.dumps(tampered) + "\n", encoding="utf-8")
    ok_after, errs_after = WORMAuditLogger.verify_chain(log_path)
    assert ok_after is False
    assert any("record_hash tampered" in e for e in errs_after)


def test_deterministic_citation_verification_and_calibration():
    c1 = _claim()
    good = [CitationRecord(statement_span=(0, 10), source_id=c1.document_id, chunk_hash=c1.chunk_hash, exact_quote=c1.exact_quote or "")]
    bad = [CitationRecord(statement_span=(0, 10), source_id=c1.document_id, chunk_hash="sha256:wrong", exact_quote=c1.exact_quote or "")]
    assert verify_citations(good, [c1]) == (1.0, [])
    score, errs = verify_citations(bad, [c1])
    assert score == 0.0 and len(errs) == 1

    raw = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98, 0.99]
    outcomes = [0, 0, 0, 1, 1, 1, 1, 1]
    iso = IsotonicCalibrator().fit(raw, outcomes)
    cal = [iso.predict(r) for r in raw]
    assert cal == sorted(cal)
    assert compute_ece(cal, outcomes) <= compute_ece(raw, outcomes)

    platt = PlattCalibrator().fit(raw, outcomes)
    assert 0.0 <= platt.predict(0.95) <= 1.0
    assert platt.predict(0.99) > platt.predict(0.20)


def test_isotonic_calibrator_order_invariance_on_tied_scores():
    raw_a = [0.92, 0.92, 0.92, 0.92, 0.99]
    out_a = [0, 1, 1, 1, 1]
    raw_b = [0.92, 0.92, 0.92, 0.92, 0.99]
    out_b = [1, 1, 1, 0, 1]
    cal_a = IsotonicCalibrator().fit(raw_a, out_a)
    cal_b = IsotonicCalibrator().fit(raw_b, out_b)
    assert cal_a.predict(0.92) == cal_b.predict(0.92) == 0.75


def test_worm_reopen_and_failed_backend_write_preserves_chain(tmp_path: Path):
    log_path = tmp_path / "worm_restart.jsonl"
    logger1 = WORMAuditLogger(log_path)
    pipeline1 = RegulatoryPipeline(audit_logger=logger1)
    c1 = _claim()
    scores = VerificationScores(
        producer_family="anthropic",
        verifier_family="openai",
        calibrated_confidence=0.995,
        citation_faithfulness=1.0,
        numeric_consistency=1.0,
    )
    pipeline1.execute(
        trace_id="trc_first",
        tenant_id="org_1",
        jurisdiction="US-OCC",
        policy_version="2026.4",
        normalized_intent="intent_1",
        active_golden_source_hash="a" * 64,
        claims=[c1],
        scores=scores,
    )

    # Reopen existing log and append another record
    logger2 = WORMAuditLogger(log_path)
    assert logger2.last_hash == logger1.last_hash
    pipeline2 = RegulatoryPipeline(audit_logger=logger2)
    pipeline2.execute(
        trace_id="trc_second",
        tenant_id="org_1",
        jurisdiction="US-OCC",
        policy_version="2026.4",
        normalized_intent="intent_2",
        active_golden_source_hash="a" * 64,
        claims=[c1],
        scores=scores,
    )
    ok, errs = WORMAuditLogger.verify_chain(log_path)
    assert ok and errs == []

    # Failed backend write must not advance last_hash
    failing_backend = MagicMock()
    failing_backend.write_record.side_effect = RuntimeError("S3 unavailable")
    prev_head = logger2.last_hash
    logger_fail = WORMAuditLogger(log_path, backends=[failing_backend])
    assert logger_fail.last_hash == prev_head
    try:
        logger_fail.append(
            AuditRecord(
                trace_id="trc_fail",
                timestamp_utc="2026-12-29T00:00:00+00:00",
                tenant_id="org_1",
                jurisdiction="US-OCC",
                policy_version="2026.4",
                cache_key="b" * 64,
                conflict_result=resolve_conflicts([c1]),
                verification=scores,
                gate_status=GateStatus.AUTO_APPROVE,
                trigger_reason="ALL_CONTROLS_PASSED",
                prev_log_hash=prev_head,
            )
        )
    except RuntimeError:
        pass
    assert logger_fail.last_hash == prev_head


def test_cache_hits_audit_bypass_writes_and_negative_cache_payload(tmp_path: Path):
    log_path = tmp_path / "worm_cache.jsonl"
    logger = WORMAuditLogger(log_path)
    pipeline = RegulatoryPipeline(audit_logger=logger)
    c1 = _claim()
    scores = VerificationScores(
        producer_family="anthropic",
        verifier_family="openai",
        calibrated_confidence=0.995,
        citation_faithfulness=1.0,
        numeric_consistency=1.0,
    )
    citations = [
        CitationRecord(
            statement_span=(0, 10),
            source_id=c1.document_id,
            chunk_hash=c1.chunk_hash,
            exact_quote=c1.exact_quote or "",
        )
    ]

    r1 = pipeline.execute(
        trace_id="trc_c1",
        tenant_id="org_1",
        jurisdiction="US-OCC",
        policy_version="2026.4",
        normalized_intent="reserve_q4",
        active_golden_source_hash="c" * 64,
        claims=[c1],
        scores=scores,
        citations=citations,
    )
    assert r1["cache_hit"] is False
    pkt = json.loads(r1["hitl_packet_json"])
    assert pkt["trace_id"] == r1["audit_record"].trace_id == "trc_c1"
    assert pkt["citations"][0]["chunk_hash"] == c1.chunk_hash
    assert pkt["gate_decision"]["status"] == "AUTO_APPROVE"
    pos_cached = pipeline.cache.get(r1["cache_key"])
    assert pos_cached is not None
    assert not {"audit_record", "hitl_packet_json", "template_a_json", "template_b_yaml"} & pos_cached.value.keys()

    # Identical read query hits cache AND writes a new WORM audit record for trc_c2
    r2 = pipeline.execute(
        trace_id="trc_c2",
        tenant_id="org_1",
        jurisdiction="US-OCC",
        policy_version="2026.4",
        normalized_intent="reserve_q4",
        active_golden_source_hash="c" * 64,
        claims=[c1],
        scores=scores,
        citations=citations,
    )
    assert r2["cache_hit"] is True
    assert r2["audit_record"].trace_id == "trc_c2"
    pkt2 = json.loads(r2["hitl_packet_json"])
    tpl_a2 = json.loads(r2["template_a_json"])
    tpl_b2 = yaml.safe_load(r2["template_b_yaml"])
    assert pkt2["trace_id"] == r2["audit_record"].trace_id == "trc_c2"
    assert tpl_a2["trace_id"] == "trc_c2"
    assert tpl_b2["verification_record"]["trace_id"] == "trc_c2"

    # Write/filing action on same intent MUST bypass cached AUTO_APPROVE
    r3 = pipeline.execute(
        trace_id="trc_c3",
        tenant_id="org_1",
        jurisdiction="US-OCC",
        policy_version="2026.4",
        normalized_intent="reserve_q4",
        active_golden_source_hash="c" * 64,
        claims=[c1],
        scores=scores,
        citations=citations,
        is_write_or_filing=True,
    )
    assert r3["cache_hit"] is False
    assert r3["gate_status"] == GateStatus.ESCALATE_HITL

    # Repeated missing-source abstention hits negative cache and still returns gate_status
    r4 = pipeline.execute(
        trace_id="trc_m1",
        tenant_id="org_1",
        jurisdiction="US-OCC",
        policy_version="2026.4",
        normalized_intent="missing_intent",
        active_golden_source_hash="d" * 64,
        claims=[],
        scores=scores,
    )
    neg_cached = pipeline.cache.get(r4["cache_key"])
    assert neg_cached is not None
    assert not {"audit_record", "hitl_packet_json", "template_a_json", "template_b_yaml"} & neg_cached.value.keys()

    r5 = pipeline.execute(
        trace_id="trc_m2",
        tenant_id="org_1",
        jurisdiction="US-OCC",
        policy_version="2026.4",
        normalized_intent="missing_intent",
        active_golden_source_hash="d" * 64,
        claims=[],
        scores=scores,
    )
    assert r4["gate_status"] == GateStatus.HARD_BLOCK
    assert r5["cache_hit"] is True
    assert r5["is_negative_cache"] is True
    assert r5["gate_status"] == GateStatus.HARD_BLOCK
    assert r5["audit_record"].trace_id == "trc_m2"
    pkt5 = json.loads(r5["hitl_packet_json"])
    tpl_a5 = json.loads(r5["template_a_json"])
    tpl_b5 = yaml.safe_load(r5["template_b_yaml"])
    assert pkt5["trace_id"] == r5["audit_record"].trace_id == "trc_m2"
    assert tpl_a5["trace_id"] == "trc_m2"
    assert tpl_b5["verification_record"]["trace_id"] == "trc_m2"

    ok, errs = WORMAuditLogger.verify_chain(log_path)
    assert ok and errs == []
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 5


def test_conflict_resolution_three_claims_and_mixed_currencies():
    # Two agreeing Tier-1 sources vs a lower-tier conflicting source must NOT false-deadlock
    t1_a = _claim(claim_id="t1_a", source_system="ERP_CORE_LEDGER", value="4250000.00")
    t1_b = _claim(claim_id="t1_b", source_system="REG_FILING_SYSTEM", value="4250000.00")
    t4_c = _claim(claim_id="t4_c", source_system="CRM_SYSTEM", value="4210000.00")
    res = resolve_conflicts([t1_a, t1_b, t4_c])
    assert res.resolution_rule == "AUTHORITY_TIER_OVERRIDE"
    assert res.winning_claim is not None and res.winning_claim.extracted_value == Decimal("4250000.00")
    assert res.discrepancy_delta == Decimal("40000.00")
    assert res.escalate_discrepancy is True

    # Mixed currencies must fail closed rather than comparing raw decimals
    usd = _claim(claim_id="usd_1", source_system="ERP_CORE_LEDGER", value="100.00")
    eur = _claim(claim_id="eur_1", source_system="REG_FILING_SYSTEM", value="100.00").model_copy(
        update={"currency": "EUR"}
    )
    mixed = resolve_conflicts([usd, eur])
    assert mixed.resolution_rule == "CURRENCY_MISMATCH"
    assert mixed.winning_claim is None
    assert mixed.escalate_discrepancy is True


def test_cache_bypasses_when_citations_or_scores_change(tmp_path: Path):
    log_path = tmp_path / "worm_cache_controls.jsonl"
    pipeline = RegulatoryPipeline(audit_logger=WORMAuditLogger(log_path))
    c1 = _claim()
    good_scores = VerificationScores(
        producer_family="anthropic",
        verifier_family="openai",
        calibrated_confidence=0.995,
        citation_faithfulness=1.0,
        numeric_consistency=1.0,
    )
    good_citations = [
        CitationRecord(
            statement_span=(0, 10),
            source_id=c1.document_id,
            chunk_hash=c1.chunk_hash,
            exact_quote=c1.exact_quote or "",
        )
    ]

    r1 = pipeline.execute(
        trace_id="trc_s1",
        tenant_id="org_1",
        jurisdiction="US-OCC",
        policy_version="2026.4",
        normalized_intent="reserve_q4",
        active_golden_source_hash="e" * 64,
        claims=[c1],
        scores=good_scores,
        citations=good_citations,
    )
    assert r1["gate_status"] == GateStatus.AUTO_APPROVE

    # Tampered citation with identical cache key and claims must bypass cached AUTO_APPROVE
    tampered_citations = [
        CitationRecord(
            statement_span=(0, 10),
            source_id=c1.document_id,
            chunk_hash="sha256:tampered",
            exact_quote=c1.exact_quote or "",
        )
    ]
    r_bad_cit = pipeline.execute(
        trace_id="trc_s2",
        tenant_id="org_1",
        jurisdiction="US-OCC",
        policy_version="2026.4",
        normalized_intent="reserve_q4",
        active_golden_source_hash="e" * 64,
        claims=[c1],
        scores=good_scores,
        citations=tampered_citations,
    )
    assert r_bad_cit["cache_hit"] is False
    assert r_bad_cit["gate_status"] == GateStatus.HARD_BLOCK

    # Verifier independence violation with identical cache key and claims must bypass cached AUTO_APPROVE
    same_family_scores = good_scores.model_copy(update={"verifier_family": "anthropic"})
    r_bad_scores = pipeline.execute(
        trace_id="trc_s3",
        tenant_id="org_1",
        jurisdiction="US-OCC",
        policy_version="2026.4",
        normalized_intent="reserve_q4",
        active_golden_source_hash="e" * 64,
        claims=[c1],
        scores=same_family_scores,
        citations=good_citations,
    )
    assert r_bad_scores["cache_hit"] is False
    assert r_bad_scores["gate_status"] == GateStatus.HARD_BLOCK
    assert r_bad_scores["trigger_reason"] == "VERIFIER_INDEPENDENCE_VIOLATION"
