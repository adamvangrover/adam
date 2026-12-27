"""T0 baseline scorer: scoring math, exclusions, tamper detection and path confinement."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from scripts.score_track_record_t0 import (GENESIS_HASH, brier_score, load_jsonl, main, quantile_pinball_crps,
                                           row_sha256, score_rows, verify_chain)

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "state" / "track_record_t0.jsonl"


def _chain(rows: list[dict]) -> str:
    prev, lines = GENESIS_HASH, []
    for row in rows:
        row = {**row, "prev_hash": prev}
        prev = row_sha256(row)
        lines.append(json.dumps(row))
    return "\n".join(lines) + "\n"


def _repo(tmp_path: Path, text: str) -> list[str]:
    (tmp_path / "t.jsonl").write_text(text)
    (tmp_path / "s.json").write_text(json.dumps({"settlements": [{"record_id": "a", "resolved_value": 1}]}))
    return ["--repo-root", str(tmp_path), "--track-record", "t.jsonl", "--settlements", "s.json", "--format", "json"]


ROWS = [{"record_id": "a", "forecast_type": "binary_prob", "predicted_prob": 0.7},
        {"record_id": "g", "forecast_type": "pre_baseline_gap"},
        {"record_id": "d", "forecast_type": "directional_only", "resolved_value": 5.0}]


def test_scoring_math():
    assert brier_score(0.624, 1) == 0.141376
    # Pinball at outcome 12: 0.1*2 + 0.5*0 + 0.1*3 = 0.5, doubled and averaged over three quantiles.
    assert quantile_pinball_crps({"0.10": 10, "0.50": 12, "0.90": 15}, 12) == 0.333333


def test_gaps_and_directional_rows_are_never_scored():
    report = score_rows(ROWS, {"a": 1, "g": 1, "d": 1})
    assert (report["binary_scored"], report["skipped_pre_baseline_gap"], report["skipped_directional_only"]) == (1, 1, 1)
    assert report["mean_brier"] == 0.09


def test_cli_scores_and_rejects_tampering(tmp_path: Path, capsys):
    text = _chain(ROWS)
    args = _repo(tmp_path, text)
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["mean_brier"] == 0.09
    _repo(tmp_path, text.replace("0.7", "0.9"))
    assert main(args) == 2


@pytest.mark.parametrize("path", ["../outside.jsonl", "/etc/passwd"])
def test_paths_outside_the_repo_are_refused(tmp_path: Path, path: str):
    with pytest.raises(ValueError, match="escapes repo root"):
        main([*_repo(tmp_path, _chain(ROWS)), "--track-record", path])


@pytest.mark.parametrize("settlements, output", [("s.json", "t.jsonl"), ("s.json", "s.json"), ("in", "in/s.json")])
def test_report_never_overwrites_an_input(tmp_path: Path, settlements: str, output: str):
    args = _repo(tmp_path, _chain(ROWS))
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "s.json").write_text((tmp_path / "s.json").read_text())
    before = (tmp_path / output).read_text()
    with pytest.raises(SystemExit):
        main([*args, "--settlements", settlements, "--output", output])
    assert (tmp_path / output).read_text() == before


def test_committed_ledger_matches_the_supplied_baseline():
    rows = load_jsonl(LEDGER)
    schema = json.loads(LEDGER.with_suffix(".schema.json").read_text())
    for row in rows:
        jsonschema.Draft202012Validator(schema).validate(row)
    assert len(rows) == 14
    assert verify_chain(rows) == (True, "47b26910684f80928297ea942c5cdd80195ce126111b12b6656dbce610b35fcc")
