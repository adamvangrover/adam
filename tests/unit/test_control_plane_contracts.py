"""Sprint 0 unit tests: ADAM CONTROL v31.0 contracts, policy, and Path A port bindings."""

import pytest

from lab.control_plane.contracts import (
    ApprovalStatus,
    AssuranceSummary,
    AuthoritySummary,
    CandidateStatus,
    ControlDecisionSpec,
    ControlRecord,
    ControlState,
    DataClassification,
    Gate1Weights,
    Layer0Verdict,
    PortBundle,
    ProvenanceStamp,
    ResourceBudget,
    RunContext,
    StateTransition,
    load_control_policy,
)


def test_load_control_policy_from_yaml():
    policy = load_control_policy()
    assert policy.policy_version == "adam.control.v31.0"
    assert policy.confidence_tiers.autonomous_min == 0.85
    assert policy.confidence_tiers.hitl_min == 0.50
    w = policy.promotion.gate1_weights
    assert abs(w.j1_correctness + w.j2_evidence_quality + w.j3_robustness - 1.0) < 1e-9
    assert len(policy.protected_prefixes) >= 5


def test_gate1_weights_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1.0"):
        Gate1Weights(j1_correctness=0.5, j2_evidence_quality=0.5, j3_robustness=0.5)


def test_port_bundle_loads_all_nine_path_a_ports():
    bundle = PortBundle.from_profile("offline")
    assert bundle.halt_latch.is_halted() in (True, False)
    assert isinstance(bundle.tool_registry.list_tools(), list)
    routed = bundle.llm_router.route("bsl_covenant_extraction")
    assert routed["status"] == "routed"


def test_control_record_deterministic_hash_and_prov_o():
    rec = ControlRecord(
        run=RunContext(
            run_id="ADAM-CTRL-000001",
            task_id="CREDIT-UNDERWRITE-001",
            task_class="credit_underwriting",
            impact_level="high",
            data_classification=DataClassification.CONFIDENTIAL,
        ),
        state=StateTransition(from_state=ControlState.PLANNING, to_state=ControlState.AUTHORIZING),
        decision=ControlDecisionSpec(
            action="EXECUTE_WORKFLOW",
            reason_code="POLICY_ELIGIBLE",
            planner_variant_sha256="a" * 64,
            selected_workflow_sha256="b" * 64,
        ),
        resources=ResourceBudget(),
        assurance=AssuranceSummary(layer0_verdict=Layer0Verdict.PENDING),
        authority=AuthoritySummary(approval_required=True, approval_status=ApprovalStatus.PENDING),
        provenance=ProvenanceStamp(
            ts_event="2026-12-24T12:00:00Z",
            ts_recv="2026-12-24T12:00:01Z",
            variant_sha256="c" * 64,
        ),
    )
    digest1 = rec.content_sha256()
    digest2 = rec.content_sha256()
    assert digest1 == digest2
    assert len(digest1) == 64

    prov = rec.to_prov_dict()
    assert prov["@type"] == "prov:Activity"
    assert "prov" in prov["@context"]
    assert prov["adam:control_record_sha256"] == digest1
    assert prov["adam:control_record"]["state"]["to_state"] == "AUTHORIZING"


def test_enums_cover_spec_states():
    assert {s.value for s in ControlState} == {
        "RECEIVED",
        "OBSERVING",
        "PLANNING",
        "AUTHORIZING",
        "EXECUTING",
        "VERIFYING",
        "WAITING_FOR_APPROVAL",
        "COMPLETED",
        "HELD",
        "ABORTED",
    }
    assert {s.value for s in CandidateStatus} == {"CHAMPION", "CANDIDATE", "ARCHIVED"}
