"""Tests for studio_artifacts.v2, Operator Inbox sources, and CAPTURE_PASS1 bundle."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from core.provenance.operator_ledger import OperatorDecision

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "apps" / "studio" / "src" / "artifacts"
SCHEMA = ROOT / "schemas" / "operator_decision.schema.json"


def test_studio_artifacts_v2_publishes_all_four_inbox_sources_and_capture_pass1() -> None:
    index = json.loads((ARTIFACTS / "index.json").read_text(encoding="utf-8"))
    assert index["version"] == "studio_artifacts.v2"
    kinds = {entry["kind"] for entry in index["artifacts"]}
    assert {
        "slice_report",
        "evidence_header",
        "hitl_queue",
        "control_plane_queue",
        "challenger_verdicts",
        "review_packets",
        "adam_loop_bundle",
    }.issubset(kinds)

    hitl = json.loads((ARTIFACTS / "hitl_queue.json").read_text(encoding="utf-8"))
    cp = json.loads((ARTIFACTS / "control_plane_queue.json").read_text(encoding="utf-8"))
    chal = json.loads((ARTIFACTS / "challenger_verdicts.json").read_text(encoding="utf-8"))
    rev = json.loads((ARTIFACTS / "review_packets.json").read_text(encoding="utf-8"))
    bundle = json.loads((ARTIFACTS / "adam_loop_bundle.json").read_text(encoding="utf-8"))

    assert hitl["pending_packets"], "HITL queue must have pending packets"
    assert cp["pending_approvals"], "Control Plane queue must have pending approvals"
    assert chal["verdicts"], "Challenger verdicts must have pending verdicts"
    assert rev["packets"], "ReviewPackets must have pending packets"

    cap = bundle["capture_pass1"]
    assert cap["snapshot_id"] == "CAPTURE_PASS1"
    assert cap["target_seal_utc"] == "2026-12-31T21:05:00Z"
    assert len(cap["artifacts"]) >= 4

    # Verify FAIL-override invariant across all published items
    all_items = (
        hitl["pending_packets"]
        + cp["pending_approvals"]
        + chal["verdicts"]
        + rev["packets"]
    )
    for item in all_items:
        if item["layer0_status"] == "FAIL":
            assert "APPROVE" not in item["allowed_actions"]
            assert "PROMOTE_RULE" not in item["allowed_actions"]


def test_operator_decision_draft_shape_conforms_to_schema_and_ledger_invariants() -> None:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    bundle = json.loads((ARTIFACTS / "adam_loop_bundle.json").read_text(encoding="utf-8"))
    cp = json.loads((ARTIFACTS / "control_plane_queue.json").read_text(encoding="utf-8"))
    item = cp["pending_approvals"][0]

    decision = OperatorDecision(
        audit_record_id=item["audit_record_id"],
        audit_record_sha256=item["audit_record_sha256"],
        task_id=item["task_id"],
        operator_id="tier2.operator",
        action="APPROVE",
        rationale="Verified Control Plane promotion policy floors.",
        failure_tags=[],
        layer0_status_at_review=item["layer0_status"],
    ).seal()
    payload = decision.to_payload()
    assert payload["@context"] == bundle["prov_context"]
    jsonschema.validate(instance=payload, schema=schema)

    with pytest.raises(ValueError, match="forbidden when layer0_status_at_review is 'FAIL'"):
        OperatorDecision(
            audit_record_id=item["audit_record_id"],
            audit_record_sha256=item["audit_record_sha256"],
            task_id=item["task_id"],
            operator_id="tier2.operator",
            action="APPROVE",
            rationale="Attempted override",
            failure_tags=[],
            layer0_status_at_review="FAIL",
        )
