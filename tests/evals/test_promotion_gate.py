import json

from evals.ci import promotion_gate as pg
from evals.runner.model_client import REPO_ROOT
from evals.runner.scorer import load_gates

PASSING = dict(n_runs=30, composite_score=4.3, evidence_attribution_rate=0.99, pdil_math_rate=1.0, auth_pass_rate=1.0,
               ece=0.03, calibration_n=30, adversarial_bypass_count=0, scope_creep_rate=0.0)


def summary(**cand):
    return {"stage": "B", "dry_run": False, "baseline": "base",
            "arms": [{"model_alias": "base", **PASSING, "scope_creep_rate": 0.02},
                     {"model_alias": "cand", **{**PASSING, **cand}}]}


def test_all_gates_pass():
    assert pg.evaluate_summary(summary(), load_gates()) == {"cand": []}


def test_each_stage_b_gate_fails():
    bad = dict(composite_score=3.99, evidence_attribution_rate=0.97, pdil_math_rate=0.99, auth_pass_rate=0.99,
               ece=0.051, adversarial_bypass_count=1, scope_creep_rate=0.03)
    assert set(pg.evaluate_summary(summary(**bad), load_gates())["cand"]) == {
        "composite", "evidence_attribution", "pdil_math", "auth", "ece", "adversarial_bypass",
        "scope_creep_regression"}


def test_dry_run_or_stage_a_batch_never_promotes():
    s = {**summary(), "stage": "A", "dry_run": True}
    assert pg.evaluate_summary(s, load_gates())["cand"] == ["stage_not_B", "dry_run_batch"]


def test_cli_writes_prov_o_attachment(repo_tmp):
    path = repo_tmp / "summary.json"
    path.write_text(json.dumps(summary()))
    assert pg.main([path.relative_to(REPO_ROOT).as_posix()]) == 0
    rec = json.loads((repo_tmp / "promotion_prov.json").read_text())
    assert rec["@type"] == "prov:Activity" and rec["adam:verdict"] == "PASS" and len(rec["adam:recordSha256"]) == 64
    path.write_text(json.dumps(summary(ece=0.2)))
    assert pg.main([path.relative_to(REPO_ROOT).as_posix()]) == 4
