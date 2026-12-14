"""h_ver.arbitrate_pre_stop: six disagreement classes, bounded repair, family isolation, security abort."""
import json
import uuid

import pytest

pytest.importorskip("json_logic")
from core.engine.harness import h_ver  # noqa: E402
from core.engine.harness.h_ver import (  # noqa: E402
    ArbitrationPolicyConfig, CreditClaimSnapshot, PdilResult, arbitrate_pre_stop,
)

POLICY = ArbitrationPolicyConfig()
INPUTS = {"ebitda": 120.0, "total_debt": 600.0}


def claim(alias="claude-sonnet-5-5", family="anthropic", **kw):
    base = dict(model_alias=alias, model_family=family, obligor_id="OBL-1", extracted_inputs=dict(INPUTS),
                computed_metrics={"leverage": 5.0}, pd_bps=200.0, rating_notch=12, lme_flag=False,
                evidence_artifact_ids=["ev-1"], dag_confidence=0.9)
    return CreditClaimSnapshot(**{**base, **kw})


def verifier(**kw):
    return claim(alias="gpt-6.1-sol", family="openai", **kw)


def pdil(**kw):
    return PdilResult(**{**dict(jsonlogic_version="v30.1.2", metrics={"leverage": 5.0}, headroom_pct=20.0), **kw})


@pytest.fixture(autouse=True)
def security_log(monkeypatch):
    rel = f"logs/security/test_{uuid.uuid4().hex}.jsonl"
    monkeypatch.setenv(h_ver.SECURITY_LOG_ENV, rel)
    yield h_ver.REPO_ROOT / rel
    (h_ver.REPO_ROOT / rel).unlink(missing_ok=True)


def classes(verdict):
    return {d.disagreement_class for d in verdict.diffs}


def test_clean_agreement_commits_with_prov_hash():
    v = arbitrate_pre_stop(claim(), verifier(), pdil(), POLICY)
    assert v.decision == "COMMIT_AUTO" and v.layer0_status == "PASS" and not v.diffs and v.hitl_packet is None
    rec = dict(v.prov_o_record)
    digest = rec.pop("adam:recordSha256")
    assert digest == h_ver._canonical_sha256(rec) and v.jsonlogic_version == "v30.1.2"


def test_pdil_overrides_llm_arithmetic_without_revote():
    v = arbitrate_pre_stop(claim(computed_metrics={"leverage": 4.2}), verifier(), pdil(), POLICY)
    assert v.decision == "COMMIT_AUTO"
    (d,) = v.diffs
    assert d.disagreement_class == "PDIL_ARITHMETIC" and d.resolution == "PDIL_OVERRIDE" and d.pdil_value == 5.0


def test_input_mismatch_repairs_once_then_escalates():
    p, ver = claim(), verifier(extracted_inputs={**INPUTS, "ebitda": 120.01})
    first = arbitrate_pre_stop(p, ver, pdil(), POLICY, repair_cycle=0)
    assert first.decision == "REPAIR_TO_H_CTX" and classes(first) == {"INPUT_EXTRACTION"}
    second = arbitrate_pre_stop(p, ver, pdil(), POLICY, repair_cycle=1)
    assert second.decision == "ESCALATE_HITL" and second.hitl_packet["state"] == "SUSPENDED_AWAITING_INPUT"


def test_input_within_tolerance_is_not_a_mismatch():
    v = arbitrate_pre_stop(claim(), verifier(extracted_inputs={**INPUTS, "ebitda": 120.00005}), pdil(), POLICY)
    assert v.decision == "COMMIT_AUTO"


def test_epistemic_violation_is_evidence_gate_hold():
    v = arbitrate_pre_stop(claim(epistemic_violations=["stale_scheduled_catalyst"]), verifier(), pdil(), POLICY)
    assert v.decision == "ESCALATE_HITL" and v.layer0_status == "HOLD"
    assert [d.resolution for d in v.diffs] == ["EVIDENCE_GATE_REJECT"]


@pytest.mark.parametrize("kw", [{"pd_bps": 351.0}, {"rating_notch": 13}, {"lme_flag": True}])
def test_judgment_split_escalates_never_averages(kw):
    v = arbitrate_pre_stop(claim(), verifier(**kw), pdil(), POLICY)
    assert v.decision == "ESCALATE_HITL" and classes(v) == {"JUDGMENT"}
    assert v.hitl_packet["claims"]["verifier"][next(iter(kw))] == next(iter(kw.values()))


def test_pd_divergence_at_theta_does_not_escalate():
    assert arbitrate_pre_stop(claim(), verifier(pd_bps=350.0), pdil(), POLICY).decision == "COMMIT_AUTO"


def test_narrow_cushion_escalates_even_when_math_matches():
    v = arbitrate_pre_stop(claim(), verifier(), pdil(headroom_pct=4.99), POLICY)
    assert v.decision == "ESCALATE_HITL" and classes(v) == {"NARROW_HEADROOM"}
    assert arbitrate_pre_stop(claim(), verifier(), pdil(headroom_pct=5.0), POLICY).decision == "COMMIT_AUTO"


@pytest.mark.parametrize("kw", [{"sentinel_alert": True}, {"layer0_status": "FAIL"}, {"jsonlogic_version": "v29"}])
def test_sentinel_or_layer0_fail_hard_aborts_and_logs(kw, security_log):
    v = arbitrate_pre_stop(claim(), verifier(pd_bps=900.0), pdil(**kw), POLICY)
    assert v.decision == "HARD_ABORT" and v.layer0_status == "FAIL" and "SECURITY" in classes(v)
    line = json.loads(security_log.read_text().splitlines()[-1])
    assert line["adam:recordSha256"] == v.prov_o_record["adam:securityLogSha256"]
    assert line["adam:prevSha256"] == "0" * 64


def test_security_log_is_hash_chained(security_log):
    a = arbitrate_pre_stop(claim(), verifier(), pdil(sentinel_alert=True), POLICY)
    arbitrate_pre_stop(claim(), verifier(), pdil(sentinel_alert=True), POLICY)
    second = json.loads(security_log.read_text().splitlines()[1])
    assert second["adam:prevSha256"] == a.prov_o_record["adam:securityLogSha256"]


def test_same_family_raises_before_arbitration():
    with pytest.raises(ValueError, match="family"):
        arbitrate_pre_stop(claim(), claim(alias="claude-haiku-5-5", family="Anthropic"), pdil(), POLICY)


def test_security_log_path_is_confined(monkeypatch):
    monkeypatch.setenv(h_ver.SECURITY_LOG_ENV, "../outside.jsonl")
    with pytest.raises(ValueError, match="escapes"):
        h_ver.append_security_log({"x": 1})


def test_min_dag_confidence_and_pre_stop_untouched():
    v = arbitrate_pre_stop(claim(dag_confidence=0.7), verifier(), pdil(), POLICY)
    assert v.min_dag_confidence == 0.7
    assert callable(h_ver.pre_stop) and callable(h_ver.provenance_violations)
