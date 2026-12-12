"""Catalyst state machine (`catalyst_state_transition` in the PDIL ruleset): every transition edge, fail-closed inputs."""
import itertools
import json

import pytest

from src.adam.core.adapters.local import JsonLogicKernel
from src.adam.core.cli import DEFAULT_KIT

PDIL = json.loads((DEFAULT_KIT / "pdil_v30_next.json").read_text())
K = JsonLogicKernel()
STATES = ("NORMAL_MONITORING", "CATALYST_WATCH", "ELEVATED_STRESS", "DISTRESSED_FREEZE")
CALM = {"hy_oas_bps": 300, "hy_5d_widening_bps": 0, "dow_close_pct": -0.5, "vix": 15, "human_release_approved": False}


def step(prior, **inputs):
    return K.evaluate(PDIL, "catalyst_state_transition", {**CALM, "prior_state": prior, **inputs})


@pytest.mark.parametrize("prior", STATES[:3])
@pytest.mark.parametrize("inputs,expected", [
    ({}, "NORMAL_MONITORING"),
    ({"hy_oas_bps": 450}, "DISTRESSED_FREEZE"), ({"hy_oas_bps": 449.99}, "ELEVATED_STRESS"),
    ({"hy_oas_bps": 375}, "ELEVATED_STRESS"), ({"hy_oas_bps": 374.99}, "NORMAL_MONITORING"),
    ({"hy_5d_widening_bps": 50}, "ELEVATED_STRESS"), ({"hy_5d_widening_bps": 49.99}, "NORMAL_MONITORING"),
    ({"hy_5d_widening_bps": 40, "dow_close_pct": 0.01, "vix": 25}, "CATALYST_WATCH"),
    ({"hy_5d_widening_bps": 39.99, "dow_close_pct": 0.01, "vix": 25}, "NORMAL_MONITORING"),
    ({"hy_5d_widening_bps": 40, "dow_close_pct": 0, "vix": 25}, "NORMAL_MONITORING"),
    ({"hy_5d_widening_bps": 40, "dow_close_pct": 0.01, "vix": 24.99}, "NORMAL_MONITORING"),
    ({"hy_5d_widening_bps": 50, "dow_close_pct": 0.01, "vix": 25}, "ELEVATED_STRESS"),
    ({"hy_oas_bps": 450, "hy_5d_widening_bps": 50, "dow_close_pct": 0.01, "vix": 25}, "DISTRESSED_FREEZE"),
])
def test_transition_edges_from_unlatched_states(prior, inputs, expected):
    assert step(prior, **inputs) == expected


@pytest.mark.parametrize("inputs", [{}, {"hy_oas_bps": 449.99}, {"hy_oas_bps": 375}, {"hy_5d_widening_bps": 50},
                                    {"hy_5d_widening_bps": 40, "dow_close_pct": 0.01, "vix": 25}])
def test_freeze_is_latched_without_human_release(inputs):
    assert step("DISTRESSED_FREEZE", **inputs) == "DISTRESSED_FREEZE"
    for not_true in (False, "true", 1):
        assert step("DISTRESSED_FREEZE", human_release_approved=not_true, **inputs) == "DISTRESSED_FREEZE"


@pytest.mark.parametrize("inputs,expected", [
    ({}, "NORMAL_MONITORING"), ({"hy_oas_bps": 449.99}, "ELEVATED_STRESS"), ({"hy_oas_bps": 450}, "DISTRESSED_FREEZE"),
    ({"hy_5d_widening_bps": 40, "dow_close_pct": 0.01, "vix": 25}, "CATALYST_WATCH"),
])
def test_freeze_released_only_by_boolean_human_approval(inputs, expected):
    assert step("DISTRESSED_FREEZE", human_release_approved=True, **inputs) == expected


def test_unlatched_states_agree_with_regime_and_divergence_rules():
    grid = itertools.product((374.99, 375, 449.99, 450), (39.99, 40, 49.99, 50), (0, 0.01), (24.99, 25))
    for oas, widening, dow, vix in grid:
        data = {"hy_oas_bps": oas, "hy_5d_widening_bps": widening, "dow_close_pct": dow, "vix": vix}
        regime = K.evaluate(PDIL, "credit_regime_classification", data)
        alert = K.evaluate(PDIL, "bidirectional_divergence_alert", data)
        expected = "CATALYST_WATCH" if regime == "NORMAL_MONITORING" and alert else regime
        for prior in STATES[:3]:
            assert step(prior, **data) == expected, (prior, data)


@pytest.mark.parametrize("prior", ["UNKNOWN", "", None, "distressed_freeze"])
def test_unknown_prior_state_is_invalid(prior):
    assert step(prior) == "INVALID_INPUT"


@pytest.mark.parametrize("field", ["prior_state", *CALM])
def test_missing_or_null_input_is_invalid(field):
    data = {**CALM, "prior_state": "NORMAL_MONITORING"}
    assert K.evaluate(PDIL, "catalyst_state_transition", {k: v for k, v in data.items() if k != field}) == "INVALID_INPUT"
    assert K.evaluate(PDIL, "catalyst_state_transition", {**data, field: None}) == "INVALID_INPUT"


def test_pending_value_fails_closed():
    with pytest.raises(ValueError):
        step("NORMAL_MONITORING", hy_oas_bps="PENDING")
