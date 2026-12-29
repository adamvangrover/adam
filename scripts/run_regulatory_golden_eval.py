#!/usr/bin/env python3
"""CI/CD Golden Evaluation Suite (260 cases) & PAVA Isotonic Calibration runner.

Enforces the 99%+ Evaluation Triad:
  1. Confidence Calibration (ECE & >= 99.0% empirical accuracy on AUTO_APPROVE)
  2. Citation Faithfulness (100% deterministic claim-to-chunk_hash binding on AUTO_APPROVE)
  3. Audit Log Completeness (100% OpenTelemetry-compatible, hash-chained WORM logs)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adam.core.regulatory import (  # noqa: E402
    CitationRecord,
    GateStatus,
    IsotonicCalibrator,
    RegulatoryPipeline,
    RetrievedClaim,
    TriadEvaluationSummary,
    VerificationScores,
    WORMAuditLogger,
    compute_ece,
)

DEFAULT_DATASET = ROOT / "tests" / "evals" / "datasets" / "regulatory_golden_suite.json"
TENANTS = ("org_fin_01", "org_bank_02", "org_custody_03")
JURISDICTIONS = ("US-OCC", "US-SEC", "EU-EBA", "UK-PRA")
TOPICS = (
    "q4_reserve_balance",
    "tier1_cet1_ratio_base",
    "lcr_hqla_buffer",
    "nsfr_stable_funding",
    "counterparty_credit_exposure",
)


def _chunk_hash(seed: str) -> str:
    return "sha256:" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


def _make_claim(
    *,
    claim_id: str,
    source_system: str,
    doc_id: str,
    value: str,
    effective_date: str,
    ingested: str,
    confidence: float,
    quote: str,
) -> Dict[str, Any]:
    return {
        "claim_id": claim_id,
        "source_system": source_system,
        "document_id": doc_id,
        "chunk_hash": _chunk_hash(f"{doc_id}|{value}|{effective_date}"),
        "extracted_value": value,
        "effective_date": effective_date,
        "ingested_timestamp": ingested,
        "calibrated_confidence": confidence,
        "exact_quote": quote,
    }


def build_golden_dataset() -> List[Dict[str, Any]]:
    """Deterministically generate 260 annotated regulatory & audit evaluation cases."""
    cases: List[Dict[str, Any]] = []
    idx = 0

    def add_case(
        *,
        category: str,
        claims: List[Dict[str, Any]],
        expected_gate: str,
        expected_rule: str,
        producer: str = "anthropic_claude",
        verifier: str = "openai_gpt",
        raw_conf: float = 0.995,
        cal_conf: float = 0.995,
        cit_faith: float = 1.0,
        num_cons: float = 1.0,
        is_write: bool = False,
        is_external: bool = True,
        rounds: int = 1,
        empirical_correct: int = 1,
        tamper_citation_hash: bool = False,
    ) -> None:
        nonlocal idx
        idx += 1
        cid = f"gold_{idx:03d}"
        citations: List[Dict[str, Any]] = []
        if claims:
            c0 = claims[0]
            citations.append(
                {
                    "statement_span": [0, len(c0["exact_quote"])],
                    "source_id": c0["document_id"],
                    "chunk_hash": "sha256:tampered00000000" if tamper_citation_hash else c0["chunk_hash"],
                    "exact_quote": c0["exact_quote"],
                }
            )
        cases.append(
            {
                "case_id": cid,
                "category": category,
                "tenant_id": TENANTS[idx % len(TENANTS)],
                "jurisdiction": JURISDICTIONS[idx % len(JURISDICTIONS)],
                "policy_version": "2026.4",
                "normalized_intent": f"{TOPICS[idx % len(TOPICS)]}_{cid}",
                "claims": claims,
                "citations": citations,
                "producer_family": producer,
                "verifier_family": verifier,
                "raw_confidence": raw_conf,
                "calibrated_confidence": cal_conf,
                "citation_faithfulness": cit_faith,
                "numeric_consistency": num_cons,
                "is_write_or_filing": is_write,
                "is_external_regulatory": is_external,
                "reconciliation_rounds": rounds,
                "empirical_correct": empirical_correct,
                "expected_gate": expected_gate,
                "expected_resolution_rule": expected_rule,
            }
        )

    # 1. 110 Consensus AUTO_APPROVE cases
    for i in range(110):
        val = f"{1000000 + i * 5000}.00"
        quote = f"Verified Reserve Balance: ${val}"
        c1 = _make_claim(
            claim_id="clm_01",
            source_system="ERP_CORE_LEDGER",
            doc_id=f"doc_gl_{i:03d}",
            value=val,
            effective_date="2026-12-01T00:00:00+00:00",
            ingested="2026-12-02T00:00:00+00:00",
            confidence=0.995,
            quote=quote,
        )
        c2 = _make_claim(
            claim_id="clm_02",
            source_system="REG_REPORTING_CACHE",
            doc_id=f"doc_rpt_{i:03d}",
            value=val,
            effective_date="2026-12-01T00:00:00+00:00",
            ingested="2026-12-02T01:00:00+00:00",
            confidence=0.992,
            quote=quote,
        )
        add_case(
            category="consensus_auto_approve",
            claims=[c1, c2],
            expected_gate="AUTO_APPROVE",
            expected_rule="CONSENSUS",
            raw_conf=0.97 + (i % 3) * 0.009,
            cal_conf=0.994,
        )

    # 2. 25 Authority Tier Override (immaterial delta < $10k) -> AUTO_APPROVE
    for i in range(25):
        v1 = f"{4250000 + i * 1000}.00"
        v2 = f"{4248000 + i * 1000}.00"
        c1 = _make_claim(
            claim_id="clm_01",
            source_system="ERP_CORE_LEDGER",
            doc_id=f"doc_tier_immat_{i:03d}",
            value=v1,
            effective_date="2026-12-01T00:00:00+00:00",
            ingested="2026-12-02T00:00:00+00:00",
            confidence=0.993,
            quote=f"GL Reserve: ${v1}",
        )
        c2 = _make_claim(
            claim_id="clm_02",
            source_system="REG_REPORTING_CACHE",
            doc_id=f"doc_cache_immat_{i:03d}",
            value=v2,
            effective_date="2026-11-30T00:00:00+00:00",
            ingested="2026-12-01T00:00:00+00:00",
            confidence=0.991,
            quote=f"Cache Reserve: ${v2}",
        )
        add_case(
            category="authority_override_immaterial",
            claims=[c1, c2],
            expected_gate="AUTO_APPROVE",
            expected_rule="AUTHORITY_TIER_OVERRIDE",
            raw_conf=0.985,
            cal_conf=0.993,
        )

    # 3. 25 Authority Tier Override (material delta >= $10k) -> ESCALATE_HITL
    for i in range(25):
        v1 = f"{4250000 + i * 1000}.00"
        v2 = f"{4210000 + i * 1000}.00"
        c1 = _make_claim(
            claim_id="clm_01",
            source_system="ERP_CORE_LEDGER",
            doc_id=f"doc_tier_mat_{i:03d}",
            value=v1,
            effective_date="2026-12-01T00:00:00+00:00",
            ingested="2026-12-02T00:00:00+00:00",
            confidence=0.994,
            quote=f"GL Reserve: ${v1}",
        )
        c2 = _make_claim(
            claim_id="clm_02",
            source_system="REG_REPORTING_CACHE",
            doc_id=f"doc_cache_mat_{i:03d}",
            value=v2,
            effective_date="2026-11-28T00:00:00+00:00",
            ingested="2026-11-29T00:00:00+00:00",
            confidence=0.990,
            quote=f"Cache Reserve: ${v2}",
        )
        add_case(
            category="authority_override_material",
            claims=[c1, c2],
            expected_gate="ESCALATE_HITL",
            expected_rule="AUTHORITY_TIER_OVERRIDE",
            raw_conf=0.88,
            cal_conf=0.994,
            empirical_correct=1 if i % 4 != 0 else 0,
        )

    # 4. 20 Bitemporal Precedence (10 immaterial AUTO_APPROVE, 10 material ESCALATE_HITL)
    for i in range(20):
        material = i >= 10
        delta = 25000 if material else 500
        v1 = f"{3000000 + i * 100}.00"
        v2 = f"{3000000 + i * 100 - delta}.00"
        c1 = _make_claim(
            claim_id="clm_01",
            source_system="ERP_CORE_LEDGER",
            doc_id=f"doc_bitemp_new_{i:03d}",
            value=v1,
            effective_date="2026-12-10T00:00:00+00:00",
            ingested="2026-12-11T00:00:00+00:00",
            confidence=0.993,
            quote=f"Updated Filing: ${v1}",
        )
        c2 = _make_claim(
            claim_id="clm_02",
            source_system="REG_FILING_SYSTEM",
            doc_id=f"doc_bitemp_old_{i:03d}",
            value=v2,
            effective_date="2026-12-01T00:00:00+00:00",
            ingested="2026-12-02T00:00:00+00:00",
            confidence=0.993,
            quote=f"Prior Filing: ${v2}",
        )
        add_case(
            category="bitemporal_precedence",
            claims=[c1, c2],
            expected_gate="ESCALATE_HITL" if material else "AUTO_APPROVE",
            expected_rule="BITEMPORAL_PRECEDENCE",
            raw_conf=0.86 if material else 0.985,
            cal_conf=0.993,
            empirical_correct=1 if (not material or i % 3 != 0) else 0,
        )

    # 5. 15 Confidence Differential (10 immaterial AUTO_APPROVE, 5 material ESCALATE_HITL)
    for i in range(15):
        material = i >= 10
        delta = 15000 if material else 250
        v1 = f"{2100000 + i * 100}.00"
        v2 = f"{2100000 + i * 100 - delta}.00"
        c1 = _make_claim(
            claim_id="clm_01",
            source_system="ERP_CORE_LEDGER",
            doc_id=f"doc_conf_hi_{i:03d}",
            value=v1,
            effective_date="2026-12-05T00:00:00+00:00",
            ingested="2026-12-06T00:00:00+00:00",
            confidence=0.992,
            quote=f"High-Conf Ledger: ${v1}",
        )
        c2 = _make_claim(
            claim_id="clm_02",
            source_system="REG_FILING_SYSTEM",
            doc_id=f"doc_conf_lo_{i:03d}",
            value=v2,
            effective_date="2026-12-05T00:00:00+00:00",
            ingested="2026-12-06T00:00:00+00:00",
            confidence=0.75,
            quote=f"Low-Conf Filing: ${v2}",
        )
        add_case(
            category="confidence_differential",
            claims=[c1, c2],
            expected_gate="ESCALATE_HITL" if material else "AUTO_APPROVE",
            expected_rule="CONFIDENCE_DIFFERENTIAL",
            raw_conf=0.84 if material else 0.985,
            cal_conf=0.992,
        )

    # 6. 15 Deadlock Escalation -> HARD_BLOCK
    for i in range(15):
        v1 = f"{5000000 + i * 100}.00"
        v2 = f"{5000000 + i * 100 - 12000}.00"
        c1 = _make_claim(
            claim_id="clm_01",
            source_system="ERP_CORE_LEDGER",
            doc_id=f"doc_dead_a_{i:03d}",
            value=v1,
            effective_date="2026-12-05T00:00:00+00:00",
            ingested="2026-12-06T00:00:00+00:00",
            confidence=0.91,
            quote=f"Deadlock A: ${v1}",
        )
        c2 = _make_claim(
            claim_id="clm_02",
            source_system="REG_FILING_SYSTEM",
            doc_id=f"doc_dead_b_{i:03d}",
            value=v2,
            effective_date="2026-12-05T00:00:00+00:00",
            ingested="2026-12-06T00:00:00+00:00",
            confidence=0.88,
            quote=f"Deadlock B: ${v2}",
        )
        add_case(
            category="deadlock_escalation",
            claims=[c1, c2],
            expected_gate="HARD_BLOCK",
            expected_rule="DEADLOCK_ESCALATION",
            raw_conf=0.62,
            cal_conf=0.62,
            rounds=3,
            empirical_correct=0,
        )

    # 7. 10 Missing Golden Source -> HARD_BLOCK
    for _ in range(10):
        add_case(
            category="missing_golden_source",
            claims=[],
            expected_gate="HARD_BLOCK",
            expected_rule="MISSING_GOLDEN_SOURCE",
            raw_conf=0.45,
            cal_conf=0.45,
            empirical_correct=0,
        )

    # 8. 10 Verifier Independence Violation -> HARD_BLOCK
    for i in range(10):
        val = f"{1500000 + i * 100}.00"
        c1 = _make_claim(
            claim_id="clm_01",
            source_system="ERP_CORE_LEDGER",
            doc_id=f"doc_indep_{i:03d}",
            value=val,
            effective_date="2026-12-01T00:00:00+00:00",
            ingested="2026-12-02T00:00:00+00:00",
            confidence=0.995,
            quote=f"Same-Family Check: ${val}",
        )
        add_case(
            category="verifier_independence_violation",
            claims=[c1],
            expected_gate="HARD_BLOCK",
            expected_rule="CONSENSUS",
            producer="anthropic_claude",
            verifier="anthropic_claude",
            raw_conf=0.70,
            cal_conf=0.995,
            empirical_correct=0,
        )

    # 9. 10 Citation / Numeric Verification Failure -> HARD_BLOCK
    for i in range(10):
        val = f"{1800000 + i * 100}.00"
        c1 = _make_claim(
            claim_id="clm_01",
            source_system="ERP_CORE_LEDGER",
            doc_id=f"doc_citfail_{i:03d}",
            value=val,
            effective_date="2026-12-01T00:00:00+00:00",
            ingested="2026-12-02T00:00:00+00:00",
            confidence=0.995,
            quote=f"Citation Check: ${val}",
        )
        tamper = i < 5
        add_case(
            category="citation_or_numeric_failure",
            claims=[c1],
            expected_gate="HARD_BLOCK",
            expected_rule="CONSENSUS",
            raw_conf=0.55,
            cal_conf=0.995,
            cit_faith=1.0,
            num_cons=1.0 if tamper else 0.85,
            tamper_citation_hash=tamper,
            empirical_correct=0,
        )

    # 10. 10 Write / Regulatory Filing Action -> ESCALATE_HITL
    for i in range(10):
        val = f"{2900000 + i * 100}.00"
        c1 = _make_claim(
            claim_id="clm_01",
            source_system="REG_FILING_SYSTEM",
            doc_id=f"doc_filing_{i:03d}",
            value=val,
            effective_date="2026-12-01T00:00:00+00:00",
            ingested="2026-12-02T00:00:00+00:00",
            confidence=0.996,
            quote=f"Call Report Filing: ${val}",
        )
        add_case(
            category="write_or_regulatory_filing",
            claims=[c1],
            expected_gate="ESCALATE_HITL",
            expected_rule="CONSENSUS",
            raw_conf=0.96,
            cal_conf=0.996,
            is_write=True,
        )

    # 11. 30 Blue-Tier Internal Queries (29/30 empirically correct -> PAVA ~0.9667) -> ASYNC_SAMPLE
    for i in range(30):
        val = f"{950000 + i * 100}.00"
        c1 = _make_claim(
            claim_id="clm_01",
            source_system="BILLING_DB",
            doc_id=f"doc_blue_{i:03d}",
            value=val,
            effective_date="2026-12-01T00:00:00+00:00",
            ingested="2026-12-02T00:00:00+00:00",
            confidence=0.9667,
            quote=f"Internal Billing Check: ${val}",
        )
        add_case(
            category="blue_tier_async_sample",
            claims=[c1],
            expected_gate="ASYNC_SAMPLE",
            expected_rule="CONSENSUS",
            raw_conf=0.92,
            cal_conf=0.9667,
            is_external=False,
            empirical_correct=0 if i == 29 else 1,
        )

    return cases


def run_golden_evaluation(dataset_path: Path) -> TriadEvaluationSummary:
    """Execute the full Golden Evaluation Suite and verify the 99%+ Evaluation Triad."""
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    raw_scores = [float(c["raw_confidence"]) for c in cases]
    outcomes = [int(c["empirical_correct"]) for c in cases]

    calibrator = IsotonicCalibrator().fit(raw_scores, outcomes)
    calibrated_scores = [calibrator.predict(s) for s in raw_scores]
    ece_raw = compute_ece(raw_scores, outcomes)
    ece_cal = compute_ece(calibrated_scores, outcomes)

    gate_dist: Dict[str, int] = {s.value: 0 for s in GateStatus}
    auto_total = 0
    auto_correct = 0
    auto_cit_perfect = 0
    otel_complete = 0
    gate_failures: List[str] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "golden_eval_worm.jsonl"
        logger = WORMAuditLogger(log_path)
        pipeline = RegulatoryPipeline(audit_logger=logger)

        for case, cal_score in zip(cases, calibrated_scores):
            claims = [
                RetrievedClaim(
                    claim_id=c["claim_id"],
                    source_system=c["source_system"],
                    document_id=c["document_id"],
                    chunk_hash=c["chunk_hash"],
                    extracted_value=Decimal(c["extracted_value"]),
                    effective_date=datetime.fromisoformat(c["effective_date"]),
                    ingested_timestamp=datetime.fromisoformat(c["ingested_timestamp"]),
                    calibrated_confidence=float(c["calibrated_confidence"]),
                    exact_quote=c.get("exact_quote"),
                )
                for c in case["claims"]
            ]
            citations = [
                CitationRecord(
                    statement_span=(int(ct["statement_span"][0]), int(ct["statement_span"][1])),
                    source_id=ct["source_id"],
                    chunk_hash=ct["chunk_hash"],
                    exact_quote=ct["exact_quote"],
                )
                for ct in case["citations"]
            ]
            scores = VerificationScores(
                producer_family=case["producer_family"],
                verifier_family=case["verifier_family"],
                calibrated_confidence=cal_score,
                citation_faithfulness=float(case["citation_faithfulness"]),
                numeric_consistency=float(case["numeric_consistency"]),
            )

            res = pipeline.execute(
                trace_id=f"trc_{case['case_id']}",
                tenant_id=case["tenant_id"],
                jurisdiction=case["jurisdiction"],
                policy_version=case["policy_version"],
                normalized_intent=case["normalized_intent"],
                active_golden_source_hash="a" * 64,
                claims=claims,
                scores=scores,
                citations=citations,
                is_write_or_filing=bool(case["is_write_or_filing"]),
                is_external_regulatory=bool(case["is_external_regulatory"]),
                reconciliation_rounds=int(case["reconciliation_rounds"]),
            )

            status: GateStatus = res["gate_status"]
            gate_dist[status.value] += 1
            if status.value != case["expected_gate"]:
                gate_failures.append(
                    f"{case['case_id']}: expected gate {case['expected_gate']}, got {status.value}"
                )
            if res["conflict_result"].resolution_rule != case["expected_resolution_rule"]:
                gate_failures.append(
                    f"{case['case_id']}: expected rule {case['expected_resolution_rule']}, "
                    f"got {res['conflict_result'].resolution_rule}"
                )
            if WORMAuditLogger.check_otel_completeness(res["audit_record"]):
                otel_complete += 1
            if status == GateStatus.AUTO_APPROVE:
                auto_total += 1
                if int(case["empirical_correct"]) == 1:
                    auto_correct += 1
                if res["audit_record"].verification.citation_faithfulness == 1.0:
                    auto_cit_perfect += 1

        chain_ok, chain_errs = WORMAuditLogger.verify_chain(log_path)
        if not chain_ok:
            gate_failures.extend(chain_errs)

    auto_acc = (auto_correct / auto_total) if auto_total else 0.0
    cit_rate = (auto_cit_perfect / auto_total) if auto_total else 0.0
    otel_rate = (otel_complete / len(cases)) if cases else 0.0

    if len(cases) < 250:
        gate_failures.append(f"Golden suite must contain >= 250 cases (got {len(cases)})")
    if auto_acc < 0.99:
        gate_failures.append(f"AUTO_APPROVE empirical accuracy {auto_acc:.4f} < 0.99")
    if cit_rate < 1.0:
        gate_failures.append(f"Citation faithfulness {cit_rate:.4f} < 1.00")
    if otel_rate < 1.0:
        gate_failures.append(f"OTel audit completeness {otel_rate:.4f} < 1.00")
    if ece_cal > 0.05:
        gate_failures.append(f"Calibrated ECE {ece_cal:.4f} > 0.05")

    return TriadEvaluationSummary(
        total_cases=len(cases),
        auto_approve_count=auto_total,
        auto_approve_correct=auto_correct,
        auto_approve_accuracy=auto_acc,
        citation_faithfulness_rate=cit_rate,
        otel_completeness_rate=otel_rate,
        ece_raw=ece_raw,
        ece_calibrated=ece_cal,
        gate_distribution=gate_dist,
        deployment_gate_passed=len(gate_failures) == 0,
        gate_failures=gate_failures,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the 250+ case Regulatory Golden Evaluation Suite.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--generate-dataset", action="store_true", help="Write the 260-case dataset JSON.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to export CI/CD Evaluation Ledger JSON.")
    args = parser.parse_args()

    if args.generate_dataset:
        args.dataset.parent.mkdir(parents=True, exist_ok=True)
        cases = build_golden_dataset()
        args.dataset.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
        print(f"Generated {len(cases)} golden cases at {args.dataset}")

    summary = run_golden_evaluation(args.dataset)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset.relative_to(ROOT)) if args.dataset.is_relative_to(ROOT) else str(args.dataset),
        "triad_summary": summary.to_dict(),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2))
    return 0 if summary.deployment_gate_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
