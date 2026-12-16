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


def test_reference_excludes_outcomes_unresolved_at_split():
    case_set, digest = load_frozen_cases(DEMO)
    base = replay(case_set, digest, POLICY)
    late = copy.deepcopy(case_set)
    late["cases"][1]["resolved_as_of"] = "2026-04-30"  # in-sample default-02 (outcome 1) resolves after the split
    out = replay(late, digest, POLICY)
    assert out["scores"] != base["scores"]
    leaked = copy.deepcopy(late)
    leaked["cases"][1]["outcome"] = 0  # an outcome not yet known at the split cannot move the reference
    assert replay(leaked, digest, POLICY)["scores"] == out["scores"]


def test_post_split_case_never_feeds_the_reference():
    case_set, digest = load_frozen_cases(DEMO)
    oos = next(i for i, c in enumerate(case_set["cases"]) if c["as_of"] > case_set["split_as_of"])
    early = copy.deepcopy(case_set)
    early["cases"][oos]["resolved_as_of"] = case_set["split_as_of"]  # malformed: resolves before it is forecast
    flipped = copy.deepcopy(early)
    kind = flipped["cases"][oos]["kind"]
    flipped["cases"][oos]["outcome"] = (1 - flipped["cases"][oos]["outcome"]) if kind == "binary" else 1e6
    base = replay(case_set, digest, POLICY)
    assert replay(early, digest, POLICY)["scores"] == base["scores"]
    assert replay(flipped, digest, POLICY)["scores"] != base["scores"]  # it is scored, never part of its benchmark


@pytest.mark.parametrize("mutate, match", [
    (lambda c: c.update(outcome=0.5, kind="binary"), "binary outcome must be 0 or 1"),
    (lambda c: c.update(kind="ordinal"), "unknown kind"),
])
def test_invalid_in_sample_labels_fail(mutate, match):
    case_set, digest = load_frozen_cases(DEMO)
    mutate(case_set["cases"][0])  # in-sample: only feeds the reference
    with pytest.raises(ReplayError, match=match):
        replay(case_set, digest, POLICY)


@pytest.mark.parametrize("forecasts, match", [
    ([{"p": 0.4}], "agent_id"),
    ([{"agent_id": "", "p": 0.4}], "agent_id"),
    ({"credit_specialist": {"p": 0.4}}, "list of objects"),
    ({}, "list of objects"),
    (None, "list of objects"),
    (["credit_specialist"], "list of objects"),
])
def test_malformed_forecasts_fail(tmp_path, forecasts, match):
    case_set, digest = load_frozen_cases(DEMO)
    case_set["cases"][-1]["forecasts"] = forecasts
    with pytest.raises(ReplayError, match=match):
        replay(case_set, digest, POLICY)
    assert main(["--cases", str(_freeze(tmp_path, case_set)), "--registry", str(_registry(tmp_path))]) == FAIL


def test_malformed_forecasts_fail_on_unscorable_case():
    case_set, digest = load_frozen_cases(DEMO)
    oos = next(c for c in case_set["cases"] if c["as_of"] > case_set["split_as_of"] and c["kind"] == "continuous")
    oos["target"] = "unseen_target"  # no in-sample reference: the case is skipped, its forecasts still validated
    oos["forecasts"] = [{"ensemble": [1.0]}]
    with pytest.raises(ReplayError, match="agent_id"):
        replay(case_set, digest, POLICY)


def test_duplicate_forecasts_fail_on_unscorable_case():
    case_set, digest = load_frozen_cases(DEMO)
    oos = next(c for c in case_set["cases"] if c["as_of"] > case_set["split_as_of"] and c["kind"] == "continuous")
    oos["target"] = "unseen_target"
    oos["forecasts"].append(dict(oos["forecasts"][0]))
    with pytest.raises(ReplayError, match="duplicate forecast"):
        replay(case_set, digest, POLICY)


def test_digest_covers_the_parsed_bytes(tmp_path, monkeypatch):
    path = _freeze(tmp_path, _demo())
    original = path.read_bytes()
    real_read_text = Path.read_text

    def read_text(self, *args, **kwargs):
        if self == path:
            pytest.fail("case file read twice: the digest must cover the parsed bytes")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    case_set, digest = load_frozen_cases(path)
    assert digest == hashlib.sha256(original).hexdigest() and case_set == json.loads(original)


def test_duplicates_fail():
    case_set, digest = load_frozen_cases(DEMO)
    dup_forecast = copy.deepcopy(case_set)
    dup_forecast["cases"][-1]["forecasts"].append(dict(dup_forecast["cases"][-1]["forecasts"][0]))
    with pytest.raises(ReplayError, match="duplicate forecast"):
        replay(dup_forecast, digest, POLICY)
    dup_case = copy.deepcopy(case_set)
    dup_case["cases"].append(copy.deepcopy(dup_case["cases"][-1]))
    with pytest.raises(ReplayError, match="duplicate case_id"):
        replay(dup_case, digest, POLICY)


def test_unit_change_on_one_target_does_not_move_weights():
    case_set, digest = load_frozen_cases(DEMO)
    for case in list(case_set["cases"]):  # add a second continuous target to pool with net_leverage_x
        if case["kind"] == "continuous":
            twin = copy.deepcopy(case)
            twin.update(case_id=case["case_id"] + "-cov", target="interest_cover_x", outcome=case["outcome"] * 0.7)
            for f in twin["forecasts"]:
                f["ensemble"] = [x * 0.6 for x in f["ensemble"]]
            case_set["cases"].append(twin)
    base = replay(case_set, digest, POLICY)
    scaled = copy.deepcopy(case_set)
    for case in scaled["cases"]:
        if case["target"] == "interest_cover_x":  # x → bps-like units
            case["outcome"] *= 100
            for f in case["forecasts"]:
                f["ensemble"] = [x * 100 for x in f["ensemble"]]
    out = replay(scaled, digest, POLICY)
    assert {a: s["skill"] for a, s in out["scores"].items()} == pytest.approx(
        {a: s["skill"] for a, s in base["scores"].items()})
    assert set(base["scores"]["credit_specialist"]["skills"]) == {"brier", "crps:net_leverage_x",
                                                                  "crps:interest_cover_x"}


def test_registry_write_is_atomic(tmp_path, monkeypatch):
    reg = _registry(tmp_path, allowed=("STATIC_FIXTURE",))
    cases, before = _freeze(tmp_path, _demo()), reg.read_bytes()

    def disk_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("lab.calibration.replay.os.replace", disk_full)
    with pytest.raises(OSError):
        main(["--cases", str(cases), "--registry", str(reg), "--write"])
    monkeypatch.undo()
    assert reg.read_bytes() == before
    assert not list(tmp_path.glob(".calibration_registry.json.*"))  # failed staging file cleaned up


def test_registry_write_ignores_planted_staging_symlink(tmp_path):
    reg = _registry(tmp_path, allowed=("STATIC_FIXTURE",))
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    (tmp_path / ".calibration_registry.json.tmp").symlink_to(victim)
    assert main(["--cases", str(_freeze(tmp_path, _demo())), "--registry", str(reg), "--write"]) == 0
    assert victim.read_text() == "keep" and not reg.is_symlink()
    assert json.loads(reg.read_text())["agents"]


def test_registry_write_keeps_file_mode(tmp_path):
    reg = _registry(tmp_path, allowed=("STATIC_FIXTURE",))
    reg.chmod(0o644)
    assert main(["--cases", str(_freeze(tmp_path, _demo())), "--registry", str(reg), "--write"]) == 0
    assert reg.stat().st_mode & 0o777 == 0o644
