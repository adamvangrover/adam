"""C2 Layer 3 replay harness: frozen cases, out-of-sample Brier/CRPS skill, registry write gate."""

import copy
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from lab.calibration.replay import (FAIL, HOLD, PASS, ReplayError, brier, crps_ensemble, load_frozen_cases, main,
                                    replay)
from src.adam.core.consensus import REGISTRY, calibrated_consensus, load_registry

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "lab" / "calibration" / "cases" / "demo_replay_2025.json"
POLICY = load_registry()["replay"]


def _freeze(tmp_path: Path, case_set: dict) -> Path:
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(case_set))
    (tmp_path / "SHA256SUMS").write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  cases.json\n")
    return path


def _demo() -> dict:
    return json.loads(DEMO.read_text())


def _registry(tmp_path: Path, allowed=("OBSERVED",)) -> Path:
    reg = load_registry()
    reg["replay"] = {**reg["replay"], "allowed_epistemic_classes": list(allowed)}
    path = tmp_path / "calibration_registry.json"
    path.write_text(json.dumps(reg))
    return path


def test_scoring_rules():
    assert brier(0.7, 1) == pytest.approx(0.09)
    assert crps_ensemble([2.0], 3.0) == pytest.approx(1.0)  # single member: CRPS = |x - y|
    assert crps_ensemble([1.0, 3.0], 2.0) == pytest.approx(1.0 - 0.5)


def test_replay_scores_out_of_sample_only():
    case_set, digest = load_frozen_cases(DEMO)
    report = replay(case_set, digest, POLICY)
    assert report["in_sample_cases"] == 8 and report["out_of_sample_cases"] == 6
    assert report["scores"]["credit_specialist"]["oos_cases"] == 6
    assert set(report["agents"]) == {"credit_specialist"}  # negative skill → weight 0 → not registered
    assert report["scores"]["generalist"]["weight"] == 0.0
    assert 0 < report["agents"]["credit_specialist"]["weight"] <= POLICY["max_weight"]
    # in-sample forecasts would not change the score: they only build the climatology
    tweaked = copy.deepcopy(case_set)
    tweaked["cases"][0]["forecasts"] = [{"agent_id": "credit_specialist", "p": 0.0}]
    assert replay(tweaked, digest, POLICY)["scores"] == report["scores"]


def test_self_reported_confidence_never_moves_weight():
    case_set, digest = load_frozen_cases(DEMO)
    base = replay(case_set, digest, POLICY)
    boosted = copy.deepcopy(case_set)
    for case in boosted["cases"]:
        for forecast in case["forecasts"]:
            forecast["confidence"] = 1.0
            forecast["self_reported_confidence"] = 1.0
    out = replay(boosted, digest, POLICY)
    assert out["scores"] == base["scores"] and out["agents"] == base["agents"]
    assert any(f["fault"] == "self_reported_confidence_ignored" for f in out["faults"])
    only_confidence = copy.deepcopy(case_set)
    for case in only_confidence["cases"]:
        case["forecasts"] = [{"agent_id": "loud_agent", "confidence": 0.99}]
    assert replay(only_confidence, digest, POLICY)["agents"] == {}


def test_min_oos_cases_required(tmp_path):
    case_set, digest = load_frozen_cases(DEMO)
    assert replay(case_set, digest, {**POLICY, "min_oos_cases": 7})["agents"] == {}


def test_unfrozen_or_tampered_case_set_fails(tmp_path):
    path = _freeze(tmp_path, _demo())
    path.write_text(path.read_text().replace('"outcome": 1', '"outcome": 0', 1))
    with pytest.raises(ReplayError, match="digest mismatch"):
        load_frozen_cases(path)
    (tmp_path / "SHA256SUMS").unlink()
    with pytest.raises(ReplayError, match="not frozen"):
        load_frozen_cases(path)
    assert main(["--cases", str(path), "--registry", str(_registry(tmp_path))]) == FAIL


def test_static_fixture_never_writes_production_policy(tmp_path):
    reg = _registry(tmp_path)
    before = reg.read_bytes()
    assert main(["--cases", str(_freeze(tmp_path, _demo())), "--registry", str(reg), "--write"]) == HOLD
    assert reg.read_bytes() == before


def test_observed_requires_https_uri(tmp_path):
    reg = _registry(tmp_path)
    case_set = {**_demo(), "epistemic_class": "OBSERVED"}
    assert main(["--cases", str(_freeze(tmp_path, case_set)), "--registry", str(reg), "--write"]) == HOLD
    assert json.loads(reg.read_text())["agents"] == {}


def test_write_updates_weights_consumed_by_consensus(tmp_path):
    reg = _registry(tmp_path, allowed=("STATIC_FIXTURE",))
    cases = _freeze(tmp_path, _demo())
    assert main(["--cases", str(cases), "--registry", str(reg)]) == PASS  # dry run
    assert json.loads(reg.read_text())["agents"] == {}
    assert main(["--cases", str(cases), "--registry", str(reg), "--write"]) == PASS
    written = load_registry(reg)
    assert set(written["agents"]) == {"credit_specialist"}
    assert written["replay_provenance"]["case_set_sha256"] == hashlib.sha256(cases.read_bytes()).hexdigest()
    assert written["policy"] == load_registry()["policy"] and written["replay"]["min_oos_cases"] == 5
    votes = [{"agent_id": "credit_specialist", "position": "hold", "evidence_sha256": "ab" * 32},
             {"agent_id": "generalist", "position": "buy", "evidence_sha256": "ab" * 32, "confidence": 0.99}]
    result = calibrated_consensus(votes, written)
    assert result["weights"]["generalist"] == 0.0 and result["tallies"] == {"hold": written["agents"][
        "credit_specialist"]["weight"]}


def test_committed_registry_has_replay_policy_and_no_fixture_weights():
    reg = load_registry(REGISTRY)
    assert reg["agents"] == {}
    assert reg["replay"]["allowed_epistemic_classes"] == ["OBSERVED"]


def test_kill_latch_holds(tmp_path, monkeypatch):
    latch = tmp_path / ".adam_halt"
    latch.write_text("maintenance")
    monkeypatch.setenv("ADAM_HALT_FILE", str(latch))
    reg = _registry(tmp_path, allowed=("STATIC_FIXTURE",))
    before = reg.read_bytes()
    assert main(["--cases", str(shutil.copy(DEMO, tmp_path / "x.json")), "--registry", str(reg), "--write"]) == HOLD
    assert reg.read_bytes() == before
