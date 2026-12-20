import json
from pathlib import Path

import pytest

from evals.runner import eval_assurance_gate as gate
from evals.runner.model_client import REPO_ROOT
from tests.evals.conftest import sha256


def _rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def test_manifest_mismatch_aborts(repo_tmp):
    artifact = repo_tmp / "fred_DGS10.csv"
    artifact.write_text("DATE,DGS10\n2026-12-19,4.99\n", encoding="utf-8")
    manifest = repo_tmp / "manifest.sha256"
    manifest.write_text(f"{sha256(artifact)}  {_rel(artifact)}\n", encoding="utf-8")

    # Tamper with on-disk bytes after sealing
    artifact.write_text("DATE,DGS10\n2026-12-19,4.50\n", encoding="utf-8")

    with pytest.raises(gate.ManifestError, match="digest mismatch"):
        gate.verify_manifest_digests(manifest)

    ledger = repo_tmp / "ledger.json"
    rc = gate.main(["--manifest", _rel(manifest), "--ledger", _rel(ledger)])
    assert rc == gate.EXIT_HARD_ABORT == 4
    assert not ledger.exists()


def test_simulated_tag_detection_aborts(repo_tmp):
    dispatch = repo_tmp / "dispatch.md"
    dispatch.write_text("DGS10 4.99% [Simulated stub]\n", encoding="utf-8")
    ledger = repo_tmp / "ledger.json"

    with pytest.raises(gate.AssuranceGateError, match="L0-SIM-01"):
        gate.check_no_simulated_tags([dispatch])

    rc = gate.main(["--dispatch", _rel(dispatch), "--ledger", _rel(ledger)])
    assert rc == gate.EXIT_HARD_ABORT == 4


def test_catalyst_expiry_transition_and_enforcement():
    retrieval_time = "2026-12-19T21:00:00Z"
    stale = [
        {
            "event": "Nov 2026 CPI Release",
            "valid_time": "2026-12-10T13:30:00Z",
            "new_state": "SCHEDULED",
        },
        {
            "event": "LULU <$95 Trigger",
            "valid_time": "2026-12-18T21:00:00Z",
            "new_state": "WATCH",
        },
        {
            "event": "Q1 2027 FOMC",
            "valid_time": "2027-01-27T19:00:00Z",
            "new_state": "SCHEDULED",
        },
    ]

    with pytest.raises(gate.AssuranceGateError, match="L0-CAT-02"):
        gate.enforce_catalyst_state_machine(stale, retrieval_time)

    transitioned = gate.transition_expired_catalysts(stale, retrieval_time)
    assert transitioned[0]["new_state"] == "EXPIRED"
    assert transitioned[0]["previous_state"] == "SCHEDULED"
    assert transitioned[1]["new_state"] == "EXPIRED"
    assert transitioned[1]["previous_state"] == "WATCH"
    assert transitioned[2]["new_state"] == "SCHEDULED"

    # Once transitioned, state machine passes cleanly
    gate.enforce_catalyst_state_machine(transitioned, retrieval_time)


def test_weighted_score_math_equals_4_22():
    rubric = gate.load_rubric("config/assurance_rubric.json")
    assert rubric["scale"] == {"min": 1.0, "max": 5.0}
    assert rubric["weights"] == {
        "grounding": 0.45,
        "reasoning": 0.35,
        "learning_reusability": 0.20,
    }
    assert gate.compute_layer1_score(4.0, 4.4, 4.4, rubric) == 4.22
    assert gate.compute_layer1_score(4.2, 4.2, 4.3, rubric) == 4.22


def test_pass_appends_to_new_ledger_and_rejects_compliance_alias(repo_tmp):
    artifact = repo_tmp / "fomc.pdf"
    artifact.write_bytes(b"%PDF-1.7 warsh 12-0")
    dispatch = repo_tmp / "dispatch.md"
    dispatch.write_text("Warsh 12-0 hike to 4.00-4.25% [OBSERVED]\n", encoding="utf-8")
    manifest = repo_tmp / "manifest.sha256"
    manifest.write_text(
        f"{sha256(artifact)}  {_rel(artifact)}\n{sha256(dispatch)}  {_rel(dispatch)}\n",
        encoding="utf-8",
    )
    ledger = repo_tmp / "decision_assurance_ledger.json"

    rc = gate.main([
        "--run-id", "ADAM-MM-V4N50-TEST",
        "--manifest", _rel(manifest),
        "--dispatch", _rel(dispatch),
        "--require-artifact", _rel(artifact),
        "--ledger", _rel(ledger),
        "--grounding", "4.0",
        "--reasoning", "4.4",
        "--learning-reusability", "4.4",
        "--append",
    ])
    assert rc == 0
    entries = json.loads(ledger.read_text(encoding="utf-8"))
    assert isinstance(entries, list) and len(entries) == 1
    assert entries[0]["layer1_rubric_canonical_1_to_5"]["provisional_weighted_score"] == 4.22

    # Inject forbidden 'compliance' alias and verify hard abort
    entries[0]["layer1_rubric_canonical_1_to_5"]["compliance_note"] = "forbidden"
    ledger.write_text(json.dumps(entries), encoding="utf-8")
    assert gate.main(["--ledger", _rel(ledger)]) == gate.EXIT_HARD_ABORT


def test_manifest_missing_required_dispatch_or_artifact_aborts(repo_tmp):
    artifact = repo_tmp / "fomc.pdf"
    artifact.write_bytes(b"%PDF-1.7 warsh 12-0")
    missing_source = repo_tmp / "bls_cpi.pdf"
    missing_source.write_bytes(b"%PDF-1.7 cpi")
    dispatch = repo_tmp / "dispatch.md"
    dispatch.write_text("Warsh 12-0 hike [OBSERVED]\n", encoding="utf-8")
    ledger = repo_tmp / "ledger.json"

    # Manifest omits dispatch -> hard abort
    manifest = repo_tmp / "manifest.sha256"
    manifest.write_text(f"{sha256(artifact)}  {_rel(artifact)}\n", encoding="utf-8")
    assert (
        gate.main(["--manifest", _rel(manifest), "--dispatch", _rel(dispatch), "--ledger", _rel(ledger)])
        == gate.EXIT_HARD_ABORT
        == 4
    )

    # Manifest includes dispatch but omits required primary artifact -> hard abort
    manifest.write_text(
        f"{sha256(artifact)}  {_rel(artifact)}\n{sha256(dispatch)}  {_rel(dispatch)}\n",
        encoding="utf-8",
    )
    assert (
        gate.main([
            "--manifest", _rel(manifest),
            "--dispatch", _rel(dispatch),
            "--require-artifact", _rel(missing_source),
            "--ledger", _rel(ledger),
        ])
        == gate.EXIT_HARD_ABORT
        == 4
    )

    # --require-artifact without --manifest -> hard abort
    assert (
        gate.main([
            "--require-artifact", _rel(artifact),
            "--ledger", "logs/decision_assurance_ledger.json",
        ])
        == gate.EXIT_HARD_ABORT
        == 4
    )


def test_out_of_range_score_aborts_even_without_append():
    rc = gate.main([
        "--ledger", "logs/decision_assurance_ledger.json",
        "--grounding", "9.9",
        "--reasoning", "4.4",
        "--learning-reusability", "4.4",
    ])
    assert rc == gate.EXIT_HARD_ABORT == 4


def test_seeded_ledger_and_dispatch_pass_gate():
    rc = gate.main([
        "--ledger", "logs/decision_assurance_ledger.json",
        "--dispatch", "market-mayhem/dispatches/vol4_no50_2026_12_19.md",
        "--rubric", "config/assurance_rubric.json",
    ])
    assert rc == 0
