import asyncio

import pytest

from core.engine.harness import h_ctrl
from core.engine.harness.h_ver import CreditClaimSnapshot, PdilResult
from core.engine.orchestrator import SUSPENDED, NexusArbitrationFlow
from tests.evals.test_h_ver_arbitration import claim, pdil, verifier


class Port:
    def __init__(self):
        self.started = []

    def start(self, name, payload):
        self.started.append((name, payload))
        return f"wf-{len(self.started)}"


def test_pre_verifier_dispatch_isolates_family_and_strips():
    with pytest.raises(ValueError):
        h_ctrl.pre_verifier_dispatch("openai", "OpenAI", {})
    out = h_ctrl.pre_verifier_dispatch("openai", "anthropic", {"claims": {"a": 1, "confidence": 0.9},
                                                                "reasoning": "cot", "stated_confidence": 0.8})
    assert out == {"claims": {"a": 1}}


def _flow_run(primary: CreditClaimSnapshot, ver: CreditClaimSnapshot, pdil_result: PdilResult, port=None,
              payload=None, repair=None):
    seen = {}
    flow = NexusArbitrationFlow(workflow_port=port)

    async def verifier_call(blind):
        seen["blind"] = blind
        return ver
    verdict = asyncio.run(flow.run(primary, payload or {"claims": {}, "reasoning": "x"}, ver.model_family,
                                   verifier_call, pdil_result, repair))
    return flow, verdict, seen


def test_commit_flow_records_audit_without_suspension():
    flow, verdict, seen = _flow_run(claim(), verifier(), pdil())
    assert verdict.decision == "COMMIT_AUTO" and "reasoning" not in seen["blind"]
    assert flow.prov_o_audit_trail == [verdict.prov_o_record] and not flow.suspended


def test_escalation_suspends_dag_and_human_override_writes_audit():
    port = Port()
    flow, verdict, _ = _flow_run(claim(), verifier(rating_notch=14), pdil(), port)
    assert verdict.decision == "ESCALATE_HITL"
    assert port.started[0][0] == "adam.hitl_review" and flow.suspended["wf-1"]["state"] == SUSPENDED
    record = flow.apply_human_override("wf-1", "COMMIT_AUTO", "credit.officer", "notch split reviewed")
    assert flow.prov_o_audit_trail[-1] is record and record["adam:event"] == "HITL_OVERRIDE"
    assert record["prov:used"] == verdict.prov_o_record["adam:recordSha256"] and not flow.suspended
    with pytest.raises(KeyError):
        flow.apply_human_override("wf-1", "COMMIT_AUTO", "credit.officer", "again")


def test_same_family_rejected_before_verifier_call():
    with pytest.raises(ValueError):
        _flow_run(claim(), claim(), pdil())
