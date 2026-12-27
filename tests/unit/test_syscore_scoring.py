"""SYSCORE T+5d forecasts: commit-time eligibility, trading-day resolution and settled-close scoring."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from scripts.score_syscore_forecasts import main, score
from src.adam.core.observation_store import ObservationStore
from src.adam.core.syscore import extract_ledgers, gaussian_ensemble, resolution_day

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
DAYS = ["2026-11-12", "2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20"]
REL = "letter.md"


def _letter(forecast: float = 7000.0) -> str:
    doc = {"ledger_id": "MM-V30.1-20261112-SYSCORE", "timestamp": "2026-11-12T17:00:00-05:00",
           "headline_arena_forecasts_t5d": [
               {"target": "SPX_INDEX", "forecast": forecast, "sigma": 100.0},
               {"target": "CDX_NA_HY_BPS", "forecast": 330, "sigma": 10},
               {"target": "MYSTERY", "forecast": 1, "sigma": 1}]}
    return f"# Letter\n\n```json\n{json.dumps(doc)}\n```\n"


def _commit(root: Path, text: str, when: str) -> None:
    (root / REL).write_text(text, encoding="utf-8")
    env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    for args in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(root), *args], check=True, env=env)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return root


def _fetch(url: str) -> str:
    assert "id=SP500" in url
    return "observation_date,SP500\n" + "".join(f"{d},{7000 + i}\n" for i, d in enumerate(DAYS))


def _score(repo: Path, tmp_path: Path) -> dict:
    return score([REL], tmp_path / "t.jsonl", tmp_path / "o.jsonl", date(2026, 11, 1), NOW, root=repo, fetcher=_fetch)


def test_scores_against_fifth_trading_day_close_and_is_idempotent(repo: Path, tmp_path: Path):
    _commit(repo, _letter(), "2026-11-12T18:00:00-05:00")
    report = _score(repo, tmp_path)
    assert (report["logged"], report["resolved"]) == (1, 1)
    assert list(report["summary"]["overall"]["continuous"]) == ["SPX_INDEX.close"]
    outcome = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()][-1]
    assert "7005" in json.dumps(outcome)  # Nov 19, the fifth trading day after Nov 12
    reasons = {s["forecast_id"].split(":")[1]: s["reason"] for s in report["skipped"]}
    assert reasons["MYSTERY"] == "target not mapped" and "CDX" in reasons["CDX_NA_HY_BPS"]
    again = _score(repo, tmp_path)
    assert (again["logged"], again["resolved"]) == (0, 0)


def test_later_edits_never_replace_the_committed_forecast(repo: Path, tmp_path: Path):
    _commit(repo, _letter(7000.0), "2026-11-12T18:00:00-05:00")
    _commit(repo, _letter(7005.0), "2026-11-25T18:00:00-05:00")
    _score(repo, tmp_path)
    logged = json.loads((tmp_path / "t.jsonl").read_text().splitlines()[0])
    assert logged["event"]["ensemble"][49] == 7000.0


def test_ledger_first_committed_after_resolution_is_not_scored(repo: Path, tmp_path: Path):
    _commit(repo, _letter(), "2026-11-20T09:00:00-05:00")
    report = _score(repo, tmp_path)
    assert report["logged"] == 0 and "committed before" in report["skipped"][0]["reason"]


def test_failed_observation_write_is_retried(repo: Path, tmp_path: Path, monkeypatch):
    _commit(repo, _letter(), "2026-11-12T18:00:00-05:00")
    with monkeypatch.context() as patch:
        def fail(self, observation):
            raise OSError("disk full")
        patch.setattr(type(ObservationStore.open(tmp_path / "probe.jsonl")), "append", fail)
        with pytest.raises(OSError):
            _score(repo, tmp_path)
    retry = _score(repo, tmp_path)
    assert (retry["logged"], retry["resolved"]) == (1, 1)


def test_shared_output_path_is_refused(tmp_path: Path):
    shared = str(tmp_path / "x.jsonl")
    with pytest.raises(SystemExit):
        main([REL, "--ledger", shared, "--observations", shared])


def test_unprinted_resolution_day_is_pending():
    issued = datetime.fromisoformat("2026-11-12T17:00:00-05:00")
    days = [date.fromisoformat(d) for d in DAYS]
    assert resolution_day(issued, days, 5, "America/New_York") == date(2026, 11, 19)
    assert resolution_day(issued, days[:4], 5, "America/New_York") is None


def test_calendar_starting_after_issue_is_refused():
    issued = datetime.fromisoformat("2026-11-12T17:00:00-05:00")
    with pytest.raises(ValueError, match="on or before the issue date"):
        resolution_day(issued, [date.fromisoformat(d) for d in DAYS[2:]], 5, "America/New_York")


def test_parser_and_ensemble():
    assert len(list(extract_ledgers(_letter()))) == 1
    assert list(extract_ledgers("```json\n{broken\n```")) == []
    ens = gaussian_ensemble(10.0, 2.0, 99)
    assert ens[49] == 10.0 and ens == sorted(ens)
    with pytest.raises(ValueError):
        gaussian_ensemble(10.0, 0.0, 99)
