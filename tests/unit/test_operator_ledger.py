"""Unit tests for ADR-005 OperatorDecision contract and hash-chained OperatorLedger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.provenance.audit_ledger import AuditLedger, AuditRecord, AuditVerificationScores
from core.provenance.operator_ledger import OperatorDecision, OperatorLedger

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "schemas" / "operator_decision.schema.json"
SAMPLE_AUDIT_HASH = "sha256:" + ("a" * 64)


def test_operator_decision_forbids_approve_on_layer0_fail():
    with pytest.raises(ValidationError, match="cannot override Layer 0 FAIL"):
        OperatorDecision(
            audit_record_sha256=SAMPLE_AUDIT_HASH,
            task_id="task-fail-001",
            operator_id="adam.operator",
            action="APPROVE",
            layer0_status_at_review="FAIL",
        )


def test_operator_decision_forbids_promote_rule_on_layer0_fail():
    with pytest.raises(ValidationError, match="cannot override Layer 0 FAIL"):
        OperatorDecision(
            audit_record_sha256=SAMPLE_AUDIT_HASH,
            task_id="task-fail-002",
            operator_id="adam.operator",
            action="PROMOTE_RULE",
            layer0_status_at_review="FAIL",
        )


def test_operator_decision_requires_rationale_on_reject_and_edit():
    for action in ("REJECT", "EDIT_WITH_REASON"):
        with pytest.raises(ValidationError, match="requires a non-empty rationale"):
            OperatorDecision(
                audit_record_sha256=SAMPLE_AUDIT_HASH,
                task_id="task-hold-001",
                operator_id="adam.operator",
                action=action,
                rationale="   ",
                layer0_status_at_review="HOLD",
            )


def test_operator_ledger_hash_chain_and_tamper_detection(tmp_path: Path):
    ledger_path = tmp_path / "operator_decisions.jsonl"
    ledger = OperatorLedger(ledger_path)

    first = ledger.append(
        OperatorDecision(
            audit_record_sha256=SAMPLE_AUDIT_HASH,
            task_id="task-hold-001",
            operator_id="adam.operator",
            action="APPROVE",
            rationale="Verified covenant headroom against 10-K.",
            failure_tags=[],
            layer0_status_at_review="HOLD",
        )
    )
    second = ledger.append(
        OperatorDecision(
            audit_record_sha256="sha256:" + ("b" * 64),
            task_id="task-fail-003",
            operator_id="adam.operator",
            action="REQUEST_REPAIR",
            rationale="Missing jsonLogic_version header.",
            failure_tags=["FIN", "EVG"],
            layer0_status_at_review="FAIL",
        )
    )

    assert first.prev_decision_sha256 is None
    assert second.prev_decision_sha256 == first.decision_sha256
    assert ledger.verify_chain() is True

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    records = ledger.read_all()
    assert len(records) == 2
    for doc in records:
        for req in schema["required"]:
            assert req in doc, f"missing required schema field {req}"

    # Tampering breaks chain verification.
    records[0]["rationale"] = "Tampered rationale"
    ledger_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n",
        encoding="utf-8",
    )
    assert ledger.verify_chain() is False


def test_build_hitl_queue_joins_audit_and_operator_ledgers(tmp_path: Path):
    audit_ledger = AuditLedger(tmp_path / "audit.jsonl")
    op_ledger = OperatorLedger(tmp_path / "operator.jsonl")

    auto_rec = audit_ledger.append(
        AuditRecord(
            task_id="task-auto",
            mode="EXECUTE",
            layer0_status="PASS",
            arbitration_decision="COMMIT_AUTO",
            verification_scores=AuditVerificationScores(min_dag_confidence=0.95),
        )
    )
    hold_rec = audit_ledger.append(
        AuditRecord(
            task_id="task-hold",
            mode="HYBRID",
            layer0_status="HOLD",
            arbitration_decision="ESCALATE_HITL",
            verification_scores=AuditVerificationScores(min_dag_confidence=0.78),
            telemetry_header="[STATE:ARBITRATE | MODE:HYBRID | TASK:task-hold | L0:HOLD]",
        )
    )
    fail_rec = audit_ledger.append(
        AuditRecord(
            task_id="task-fail",
            mode="EXECUTE",
            layer0_status="FAIL",
            arbitration_decision="HARD_ABORT",
            verification_scores=AuditVerificationScores(min_dag_confidence=0.40),
        )
    )

    assert auto_rec.record_sha256.startswith("sha256:")
    queue_before = op_ledger.build_hitl_queue(audit_ledger.read_all())
    assert [q["task_id"] for q in queue_before] == ["task-hold", "task-fail"]
    assert queue_before[0]["status"] == "PENDING"
    assert "APPROVE" in queue_before[0]["allowed_actions"]
    assert "APPROVE" not in queue_before[1]["allowed_actions"]

    op_decision = op_ledger.append(
        OperatorDecision(
            audit_record_id=hold_rec.record_id,
            audit_record_sha256=hold_rec.record_sha256,
            task_id=hold_rec.task_id,
            operator_id="adam.operator",
            action="APPROVE",
            rationale="Approved for release.",
            layer0_status_at_review="HOLD",
        )
    )
    assert op_decision.to_payload()["prov:used"][0]["@id"] == hold_rec.to_payload()["@id"]
    queue_after = op_ledger.build_hitl_queue(audit_ledger.read_all())
    assert queue_after[0]["audit_record_id"] == hold_rec.record_id
    assert queue_after[0]["status"] == "RESOLVED"
    assert queue_after[0]["resolution"]["action"] == "APPROVE"
    assert queue_after[1]["status"] == "PENDING"
    assert fail_rec.record_sha256 == queue_after[1]["audit_record_sha256"]


def test_publish_studio_artifacts_handles_active_kill_latch(tmp_path: Path, monkeypatch):
    import scripts.publish_studio_artifacts as pub

    (tmp_path / ".adam_halt").write_text("maintenance halt", encoding="utf-8")

    class _HaltedProc:
        returncode = 2
        stdout = ""
        stderr = "adam: HOLD — maintenance halt"

    monkeypatch.setattr(pub, "ROOT", tmp_path)
    monkeypatch.setattr(pub.subprocess, "run", lambda *a, **kw: _HaltedProc())

    report = pub._slice_report()
    assert report["layer0_status"] == "HOLD"
    assert report["exit_code"] == 2
    assert "maintenance halt" in report["error"]


def test_loop_bundle_checks_digests_independently_of_layer0(monkeypatch):
    import scripts.publish_studio_artifacts as pub

    assert pub._adam_loop_bundle({"layer0_status": "FAIL"}, "sha256:x")["manifest_ok"] is True
    monkeypatch.setattr(pub, "manifest_findings", lambda manifest: ["protected asset digest mismatch: x"])
    bundle = pub._adam_loop_bundle({"layer0_status": "HOLD"}, "sha256:x")
    assert bundle["manifest_ok"] is False
    assert bundle["capture_pass1"]["seal_status"] == "MANIFEST_MISMATCH"
