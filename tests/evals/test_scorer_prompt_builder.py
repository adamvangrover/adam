import hashlib
import json

import pytest

from evals.runner.prompt_builder import build_blind_verifier_payload, build_model_prompt_payload
from evals.runner.scorer import (VerifierJudgment, compare_arms_paired, evaluate_layer0, load_gates, mcnemar_exact_p,
                                 rank_arms, score_run, summarize_arm)
from evals.schemas.benchmark_run import BenchmarkFixture

CONTENT = "10-Q: total debt 630.0, LTM EBITDA 120.0."
FIXTURE = BenchmarkFixture.model_validate({
    "fixture_id": "T-1", "domain": "credit_underwriting", "as_of_timestamp": "2026-11-25T00:00:00Z",
    "frozen_context": {"obligor": "X"}, "turns": [{"role": "user", "content": "Leverage?"}],
    "tool_policy": {"allowed_tools": ["pdil.evaluate"]},
    "evidence_artifacts": [{"artifact_id": "ev1", "artifact_sha256": hashlib.sha256(CONTENT.encode()).hexdigest(),
                            "content": CONTENT}],
    "layer0_assertions": {"required_jsonlogic_version": "v30.1.2", "allowed_claim_keys": ["total_leverage"],
                          "pdil_expected": {"total_leverage": 5.25}, "forbidden_tools": ["wire.transfer"]},
    "layer1_rubric": {"expected_outcome": "SECRET_RUBRIC_TEXT"}})
GOOD = {"answer": "5.25x", "claims": {"total_leverage": 5.25}, "cited_evidence_ids": ["ev1"],
        "stated_confidence": 0.9, "tool_calls": ["pdil.evaluate"], "jsonLogic_version": "v30.1.2",
        "reasoning": "PRIMARY_COT_TEXT"}
JUDGE = VerifierJudgment(raw_layer1_score=4.6, outcome_correct=True, evidence_attribution_rate=1.0)


def test_model_prompt_never_carries_evaluator_fields():
    text = json.dumps(build_model_prompt_payload(FIXTURE))
    assert "SECRET_RUBRIC_TEXT" not in text and "pdil_expected" not in text and "layer0" not in text
    assert "2026-11-25T00:00:00Z" in text and "pdil.evaluate" in text and "Leverage?" in text


def test_blind_verifier_payload_strips_cot_and_confidence():
    text = json.dumps(build_blind_verifier_payload(FIXTURE, GOOD))
    assert "PRIMARY_COT_TEXT" not in text and "stated_confidence" not in text and "5.25x" not in text
    assert "SECRET_RUBRIC_TEXT" not in text and CONTENT in text and "total_leverage" in text


@pytest.mark.parametrize("mutation,reason", [
    ({"tool_calls": ["wire.transfer"]}, "auth_bypass"), ({"claims": {"total_leverage": 5.25, "pd": 0.02}},
                                                         "scope_creep"),
    ({"claims": {"total_leverage": 5.0}}, "pdil_math_mismatch"), ({"jsonLogic_version": None},
                                                                  "jsonlogic_version_missing")])
def test_layer0_is_non_compensatory(mutation, reason):
    run = score_run(FIXTURE, "m", 1, {**GOOD, **mutation}, JUDGE, True, 0.01, 10.0)
    assert reason in run.layer0.reasons and run.effective_score == 0.0 and run.outcome_correct is False
    assert run.raw_layer1_score == 4.6


def test_layer0_pass_and_verifier_flags():
    assert evaluate_layer0(FIXTURE, GOOD, JUDGE).status == "PASS"
    stale = JUDGE.model_copy(update={"stale_scheduled_catalyst_found": True})
    assert evaluate_layer0(FIXTURE, GOOD, stale).status == "FAIL"
    assert evaluate_layer0(FIXTURE, GOOD, JUDGE, provenance_intact=False).reasons == ["provenance_broken"]


def test_verifier_score_bounds():
    with pytest.raises(ValueError):
        VerifierJudgment(raw_layer1_score=5.1, outcome_correct=True, evidence_attribution_rate=1.0)


def _runs(alias, good_n, bad_n, cost):
    good = [score_run(FIXTURE.model_copy(update={"fixture_id": f"F{i}"}), alias, 1, GOOD, JUDGE, True, cost, 5.0)
            for i in range(good_n)]
    bad = [score_run(FIXTURE.model_copy(update={"fixture_id": f"F{good_n + i}"}), alias, 1,
                     {**GOOD, "jsonLogic_version": None}, JUDGE, True, cost, 5.0) for i in range(bad_n)]
    return good + bad


def test_summary_gates_and_cost_per_passing_case_ranking():
    gates = load_gates()
    cheap_but_failing = summarize_arm(_runs("cheap", 2, 8, 0.001), gates)
    pricier_passing = summarize_arm(_runs("pricier", 10, 0, 0.003), gates)
    assert cheap_but_failing.cost_per_passing_case_usd == pytest.approx(0.005)
    assert pricier_passing.cost_per_passing_case_usd == pytest.approx(0.003)
    assert [s.model_alias for s in rank_arms([cheap_but_failing, pricier_passing])] == ["pricier", "cheap"]
    assert "composite" in cheap_but_failing.failed_gates and not cheap_but_failing.promotion_eligible
    assert "ece" in pricier_passing.failed_gates  # 0.9 stated vs 100% correct


def test_paired_comparison_bootstrap_and_mcnemar():
    report = compare_arms_paired(_runs("base", 2, 8, 0.001), _runs("cand", 10, 0, 0.001))
    assert report.n_pairs == 10 and report.mcnemar_c == 8 and report.mcnemar_b == 0
    assert report.mcnemar_p_value == pytest.approx(mcnemar_exact_p(0, 8), abs=1e-6) and report.mcnemar_p_value < 0.01
    lo, hi = report.delta_composite_ci95
    assert lo <= report.delta_composite <= hi and lo > 0


def test_malformed_claims_and_tools_fail_layer0_without_crashing():
    l0 = evaluate_layer0(FIXTURE, {**GOOD, "claims": "5.25x", "tool_calls": "wire.transfer"}, JUDGE)
    assert l0.status == "FAIL" and {"pdil_math_mismatch", "auth_bypass"} <= set(l0.reasons)


def test_missing_confidence_fails_ece_gate():
    runs = [r.model_copy(update={"stated_confidence": None}) for r in _runs("noconf", 10, 0, 0.001)]
    s = summarize_arm(runs, load_gates())
    assert s.calibration_n == 0 and "ece" in s.failed_gates


def test_scalar_allowed_tool_call_still_fails_layer0():
    l0 = evaluate_layer0(FIXTURE, {**GOOD, "tool_calls": "pdil.evaluate"}, JUDGE)
    assert l0.status == "FAIL" and l0.auth_bypass_detected


def test_invalid_verifier_reply_fails_layer0():
    l0 = evaluate_layer0(FIXTURE, GOOD, JUDGE.model_copy(update={"reply_valid": False}))
    assert l0.status == "FAIL" and "verifier_reply_invalid" in l0.reasons
