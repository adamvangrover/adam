"""PDIL deterministic kernels: rule boundaries, missing variables, divide-by-zero, non-finite inputs."""
import json
import math

import pytest

from src.adam.core.adapters.local import JsonLogicKernel
from src.adam.core.cli import DEFAULT_KIT

PDIL = json.loads((DEFAULT_KIT / "pdil_v30_next.json").read_text())
K = JsonLogicKernel()
NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("oas,widening,expected", [
    (450, 0, "DISTRESSED_FREEZE"), (449.99, 0, "ELEVATED_STRESS"), (375, 0, "ELEVATED_STRESS"),
    (374.99, 50, "ELEVATED_STRESS"), (374.99, 49.99, "NORMAL_MONITORING"),
])
def test_credit_regime_boundaries(oas, widening, expected):
    assert K.evaluate(PDIL, "credit_regime_classification",
                      {"hy_oas_bps": oas, "hy_5d_widening_bps": widening}) == expected


@pytest.mark.parametrize("icr,expected", [
    (1.0999, "DOUBTFUL"), (1.1, "SUBSTANDARD"), (1.4999, "SUBSTANDARD"), (1.5, "SPECIAL_MENTION"),
    (1.8499, "SPECIAL_MENTION"), (1.85, "PASS_WATCH"),
])
def test_snc_grade_boundaries(icr, expected):
    assert K.evaluate(PDIL, "snc_grade_from_icr", {"stressed_icr": icr}) == expected


@pytest.mark.parametrize("widening,dow,vix,expected", [
    (40, 0.01, 25, True), (39.99, 0.01, 25, False), (40, 0, 25, False), (40, 0.01, 24.99, False),
])
def test_bidirectional_divergence_boundaries(widening, dow, vix, expected):
    data = {"hy_5d_widening_bps": widening, "dow_close_pct": dow, "vix": vix}
    assert K.evaluate(PDIL, "bidirectional_divergence_alert", data) is expected


CLEAN_L0 = {"epistemic_laundering_violations": 0, "pdil_version_present": True, "evaluator_integrity_ok": True,
            "max_series_lag_days": 1, "unsealed_hash_count": 0, "is_tier2_publication": False,
            "human_approval_valid": False, "sentinel_veto_triggered": False}


@pytest.mark.parametrize("override,expected", [
    ({}, "PASS"), ({"max_series_lag_days": 2}, "HOLD"), ({"unsealed_hash_count": 1}, "HOLD"),
    ({"is_tier2_publication": True}, "HOLD"), ({"sentinel_veto_triggered": True}, "HOLD"),
    ({"evaluator_integrity_ok": False}, "FAIL"), ({"epistemic_laundering_violations": 1, "unsealed_hash_count": 1}, "FAIL"),
])
def test_layer0_boundaries_and_fail_over_hold(override, expected):
    assert K.evaluate(PDIL, "layer0_gate_status", {**CLEAN_L0, **override}) == expected


def test_layer1_weights_and_multiplicative_gate():
    l1 = K.evaluate(PDIL, "layer1_weighted_score",
                    {"analytical_accuracy": 1.0, "epistemic_governance": 1.0, "actionability_pareto": 1.0})
    assert l1 == pytest.approx(1.0)
    assert K.evaluate(PDIL, "effective_autonomous_score", {"layer0_status": "HOLD", "layer1_score": l1}) == 0.0
    assert K.evaluate(PDIL, "effective_autonomous_score", {"layer0_status": "PASS", "layer1_score": l1}) == l1


@pytest.mark.parametrize("missing", sorted(CLEAN_L0))
def test_missing_layer0_variable_fails_closed(missing):
    # human_approval_valid is only read (short-circuit) for Tier 2 publications
    base = {**CLEAN_L0, "is_tier2_publication": missing == "human_approval_valid"}
    data = {k: v for k, v in base.items() if k != missing}
    with pytest.raises(KeyError, match=missing):
        K.evaluate(PDIL, "layer0_gate_status", data)
    with pytest.raises(KeyError, match=missing):
        K.evaluate(PDIL, "layer0_gate_status", {**data, missing: None})


def test_var_with_default_is_not_required():
    ruleset = {"jsonLogic_version": "t", "rules": {"r": {"+": [{"var": ["x", 2]}, 1]}}}
    assert K.evaluate(ruleset, "r", {}) == 3


@pytest.mark.parametrize("expr,data,expected", [
    ({">=": [{"var": "a.b"}, 1]}, {"a": {"b": 2}}, True),
    ({"==": [{"var": "xs.1"}, 5]}, {"xs": [4, 5]}, True),
    ({"!!": [{"var": [""]}]}, {"k": 1}, True),
    ({"some": [{"var": "xs"}, {">": [{"var": ""}, 4]}]}, {"xs": [4, 5]}, True),
    ({"reduce": [{"var": "xs"}, {"+": [{"var": "current"}, {"var": "accumulator"}]}, 0]}, {"xs": [1, 2]}, 3),
    ({"reduce": [{"var": "xs"}, {"+": [{"var": "current.v"}, {"var": "accumulator"}]}, 1]},
     {"xs": [{"v": 1}, {"v": 2}]}, 4),
    ({"map": [{"var": "xs"}, {"var": "-1"}]}, {"xs": [[1, 2], [3]]}, [2, 3]),
    ({"reduce": [{"var": "xs"}, {"var": "accumulator"}, {"var": "absent_but_unused"}]}, {"xs": [1]}, {"var": "absent_but_unused"}),
])
def test_dotted_whole_data_and_scoped_vars_resolve(expr, data, expected):
    assert K.evaluate({"jsonLogic_version": "t", "rules": {"r": expr}}, "r", data) == expected


@pytest.mark.parametrize("items", [[{"ok": True}, {}], [{"ok": True}, {"ok": None}]])
def test_missing_field_inside_scoped_rule_fails_closed(items):
    rule = {"some": [{"var": "items"}, {"==": [{"var": "ok"}, False]}]}
    with pytest.raises(KeyError, match="'ok'"):
        K.evaluate({"jsonLogic_version": "t", "rules": {"r": rule}}, "r", {"items": items})


def test_explicit_null_default_is_not_required():
    rule = {"==": [{"var": ["x", None]}, None]}
    assert K.evaluate({"jsonLogic_version": "t", "rules": {"r": rule}}, "r", {}) is True


def test_out_of_range_index_fails_closed():
    with pytest.raises(KeyError, match="xs.5"):
        K.evaluate({"jsonLogic_version": "t", "rules": {"r": {"var": "xs.5"}}}, "r", {"xs": [1]})
    rule = {"var": ["xs.5", 0]}
    assert K.evaluate({"jsonLogic_version": "t", "rules": {"r": rule}}, "r", {"xs": [1]}) == 0


def test_missing_dotted_var_fails_closed():
    with pytest.raises(KeyError, match="a.c"):
        K.evaluate({"jsonLogic_version": "t", "rules": {"r": {"==": [{"var": "a.c"}, False]}}}, "r", {"a": {"b": 1}})


@pytest.mark.parametrize("expr,data", [({"/": [{"var": "a"}, {"var": "b"}]}, {"a": 1, "b": 0}),
                                       ({"%": [{"var": "a"}, {"var": "b"}]}, {"a": 1, "b": 0}),
                                       ({"*": [{"var": "a"}, 2]}, {"a": INF})])
def test_divide_by_zero_and_non_finite_raise(expr, data):
    with pytest.raises(ValueError):
        K.evaluate({"jsonLogic_version": "t", "rules": {"r": expr}}, "r", data)


rust_ext = pytest.importorskip("rust_ext")


def _gate(conviction=0.9, vpin=0.5, dscr=1.5, forbid=False, quality=4.0):
    return rust_ext.RustPDILGatekeeper().evaluate_gate(b'{"a": 1}', conviction, vpin, dscr, forbid, quality)


@pytest.mark.parametrize("kwargs,status", [
    ({"conviction": 0.85, "vpin": 0.82, "dscr": 1.05}, "COMMIT_CANDIDATE"),
    ({"conviction": 0.8499}, "ABSTAIN_JEV_LOW_CONVICTION"), ({"vpin": 0.8201}, "BLOCK_CBF_VPIN_TOXICITY"),
    ({"dscr": 1.0499}, "BLOCK_DSCR_FLOOR_BREACH"), ({"forbid": True}, "BLOCK_CEDAR_FORBID"),
    ({"quality": 3.0}, "HUMAN_ESCALATE"), ({"quality": 2.999}, "BLOCK_AND_LOG"), ({"quality": 9.0}, "COMMIT_CANDIDATE"),
])
def test_rust_gate_boundaries(kwargs, status):
    gate, score, digest, route = _gate(**kwargs)
    assert route == status and len(digest) == 64
    assert (gate == 0) == (score == 0.0) or route in ("HUMAN_ESCALATE", "BLOCK_AND_LOG")
    assert score <= 5.0


@pytest.mark.parametrize("field", ["conviction", "vpin", "dscr", "quality"])
@pytest.mark.parametrize("value", [NAN, INF, -INF])
def test_rust_gate_rejects_non_finite(field, value):
    gate, score, _, route = _gate(**{field: value})
    assert (gate, score, route) == (0, 0.0, "BLOCK_NON_FINITE_INPUT")
    assert not math.isnan(score)


def test_rust_gate_rejects_malformed_json():
    with pytest.raises(ValueError, match="JCS_REJECT"):
        rust_ext.RustPDILGatekeeper().evaluate_gate(b"{not json", 0.9, 0.5, 1.5, False, 4.0)


def test_strict_vars_only_inside_kernel():
    from json_logic import jsonLogic
    assert jsonLogic({"var": "absent"}, {}) is None
