import json
import shlex
from datetime import date, datetime, timezone

import pytest

from core.credit_sentinel import stress_engine
from src.adam.core.observation import Observation, SourceRef, TimeAxes
from src.adam.core.observation_store import ObservationStore
from tests.unit.test_stress_console_math import BLTC, _call


def _rates(tmp_path, sofr, oas):
    path = tmp_path / "observations.jsonl"
    store = ObservationStore.open(path)
    for name, values in (("SOFR_SPOT_PCT", (4.0, sofr)), ("US_HY_OAS", (3.5, oas / 100))):
        for day, value in zip((21, 22), values):
            at = datetime(2026, 12, day, 21, tzinfo=timezone.utc)
            store.append(Observation(instrument_id=name, field=f"{name}.close", kind="observed", unit="percent",
                                     value=str(value), times=TimeAxes(valid_time=at, recorded_time=at),
                                     source=SourceRef(source_id="test")))
    return path


@pytest.mark.parametrize("sofr", [3.0, 4.17, 6.5])
def test_engine_matches_the_stress_console(sofr):
    console = _call("capitalStructureStress", {**BLTC, "sofrPct": sofr})
    terms = json.loads((stress_engine.LEDGERS / "BLTC.json").read_text())["terms"]
    out = stress_engine.stress(terms, stress_engine.Decimal(str(sofr)))
    assert out == {"senior_rate_pct": console["credit"]["seniorAprPct"], "dscr": console["credit"]["dscr"],
                   "net_cash_flow": console["netCashFlow"], "enterprise_value": console["enterpriseValue"],
                   "senior_recovery_pct": console["seniorRecoveryPct"], "junior_recovery_pct": console["juniorRecoveryPct"]}


def test_command_prints_one_row_with_provenance_and_fails_closed(capsys):
    assert stress_engine.main(["--ledger", "BLTC-2026-12-23"]) == 0
    out = capsys.readouterr().out
    assert len(out.splitlines()) == 5 and "0.973x (-0.001)" in out and "[MODEL EST.]" in out
    assert "stress_engine.v2 (stress_report.v1) from ledger sha256:" in out and "and rates sha256:" in out
    for bad in ("BLTC-2026-12-25", "BLTC-2026-11-01", "ZZZ-2026-12-23", "../BLTC-2026-12-23"):
        assert stress_engine.main(["--ledger", bad]) == 4


@pytest.mark.parametrize("as_of, session", [("2026-12-23", "2026-12-23"), ("2026-12-20", "2026-12-18")])
def test_obligor_alone_uses_the_latest_session(as_of, session):
    assert stress_engine.run("BLTC", as_of=date.fromisoformat(as_of))["session"] == session


def test_stale_or_missing_sessions_are_refused(tmp_path):
    rates = _rates(tmp_path, 4.0, 350)
    assert stress_engine.run("BLTC", as_of=date(2026, 12, 27), rates=rates)["session"] == "2026-12-22"
    for as_of in (date(2026, 12, 28), date(2026, 12, 20)):
        with pytest.raises(ValueError, match="no recent session"):
            stress_engine.run("BLTC", as_of=as_of, rates=rates)


@pytest.mark.parametrize("sofr, oas, shown", [
    (4.09, 364, False), (4.10, 350, True), (3.90, 350, True), (4.0, 365, True), (4.0, 335, True), (4.0, 336, False),
])
def test_waterfall_appears_only_after_a_large_move(tmp_path, sofr, oas, shown):
    result = stress_engine.run("BLTC-2026-12-22", rates=_rates(tmp_path, sofr, oas))
    assert ("First-lien recovery" in stress_engine.render(result)) is shown
    assert "First-lien recovery" in stress_engine.render(result, full=True)


def test_skill_command_runs():
    text = (stress_engine.ROOT / "skills/credit-stress-view/SKILL.md").read_text()
    command = shlex.split(next(line for line in text.splitlines() if line.startswith("python -m")))
    assert command[2] == stress_engine.__name__
    assert stress_engine.main([*command[3:], "--as-of", "2026-12-28"]) == 0
