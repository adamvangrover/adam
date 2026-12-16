"""Unit tests covering every branch of assets/rules/arbitration_decision_v30.1.2.json."""

from __future__ import annotations

import pytest

from core.engine.harness.arbitration import (
    ARBITRATION_RULESET_PATH,
    ArbitrationInputs,
    evaluate_arbitration,
    load_arbitration_ruleset,
)
from src.adam.core.adapters.local import JsonLogicKernel


def _base(**overrides) -> ArbitrationInputs:
    params = dict(
        sentinel_alert=False,
        layer0_status="PASS",
        min_dag_confidence=0.92,
        impact_level="LOW",
        lme_classification_split=False,
        pd_divergence_bps=10.0,
        pd_divergence_theta_bps=50.0,
        rating_notch_delta=0,
        narrow_headroom=False,
        extraction_mismatch=False,
        repair_cycle_count=0,
        headroom_delta_breach=False,
    )
    params.update(overrides)
    return ArbitrationInputs(**params)


# --- Rule 1: HARD_ABORT ------------------------------------------------------------------------

def test_rule1_hard_abort_on_sentinel_alert():
    res = evaluate_arbitration(_base(sentinel_alert=True))
    assert res.decision == "HARD_ABORT"
    assert res.jsonlogic_version == "arbitration_decision_v30.1.2"


def test_rule1_hard_abort_on_layer0_fail():
    res = evaluate_arbitration(_base(layer0_status="FAIL"))
    assert res.decision == "HARD_ABORT"


def test_rule1_hard_abort_on_unknown_layer0_status_fail_closed():
    res = evaluate_arbitration(_base(layer0_status="UNKNOWN"))
    assert res.decision == "HARD_ABORT"


def test_rule1_hard_abort_on_low_confidence():
    res = evaluate_arbitration(_base(min_dag_confidence=0.49))
    assert res.decision == "HARD_ABORT"


def test_rule1_precedence_over_hitl_and_repair():
    res = evaluate_arbitration(
        _base(sentinel_alert=True, impact_level="HIGH", extraction_mismatch=True, repair_cycle_count=0)
    )
    assert res.decision == "HARD_ABORT"


# --- Rule 2: ESCALATE_HITL (governance / credit triggers) --------------------------------------

@pytest.mark.parametrize(
    "overrides",
    [
        {"layer0_status": "HOLD"},
        {"impact_level": "HIGH"},
        {"lme_classification_split": True},
        {"pd_divergence_bps": 55.0, "pd_divergence_theta_bps": 50.0},
        {"rating_notch_delta": 1},
        {"narrow_headroom": True},
    ],
    ids=[
        "layer0_hold",
        "high_impact",
        "lme_split",
        "pd_divergence_gt_theta",
        "rating_notch_delta_ge_1",
        "narrow_headroom",
    ],
)
def test_rule2_escalate_hitl_branches(overrides):
    res = evaluate_arbitration(_base(**overrides))
    assert res.decision == "ESCALATE_HITL"


def test_rule2_pd_divergence_equal_to_theta_does_not_escalate():
    res = evaluate_arbitration(_base(pd_divergence_bps=50.0, pd_divergence_theta_bps=50.0))
    assert res.decision == "COMMIT_AUTO"


# --- Rule 3: REPAIR_TO_H_CTX -------------------------------------------------------------------

def test_rule3_repair_to_h_ctx_on_first_extraction_mismatch():
    res = evaluate_arbitration(_base(extraction_mismatch=True, repair_cycle_count=0))
    assert res.decision == "REPAIR_TO_H_CTX"


# --- Rule 4: ESCALATE_HITL (post-repair / headroom delta / confidence < 0.85) ------------------

def test_rule4_escalate_hitl_on_post_repair_extraction_mismatch():
    res = evaluate_arbitration(_base(extraction_mismatch=True, repair_cycle_count=1))
    assert res.decision == "ESCALATE_HITL"


def test_rule4_escalate_hitl_on_headroom_delta_breach():
    res = evaluate_arbitration(_base(headroom_delta_breach=True))
    assert res.decision == "ESCALATE_HITL"


@pytest.mark.parametrize("conf", [0.50, 0.72, 0.8499])
def test_rule4_escalate_hitl_on_confidence_between_050_and_085(conf):
    res = evaluate_arbitration(_base(min_dag_confidence=conf))
    assert res.decision == "ESCALATE_HITL"


# --- Rule 5: COMMIT_AUTO -----------------------------------------------------------------------

def test_rule5_commit_auto_at_boundary_085():
    res = evaluate_arbitration(_base(min_dag_confidence=0.85, impact_level="MEDIUM"))
    assert res.decision == "COMMIT_AUTO"
    assert len(res.ruleset_sha256) == 64


# --- Kernel strictness -------------------------------------------------------------------------

def test_kernel_fails_closed_on_missing_variable():
    ruleset, _ = load_arbitration_ruleset(ARBITRATION_RULESET_PATH)
    kernel = JsonLogicKernel()
    with pytest.raises(KeyError):
        kernel.evaluate(ruleset, "arbitration_decision", {"sentinel_alert": False})
