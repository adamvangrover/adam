import json

import pytest

from core.credit_sentinel import stress_engine
from prompt_library.loader import load_prompt_template
from prompt_library.shadow import load_edits, render_shadow
from tests.unit.test_stress_console_math import BLTC, _call

BOTH = ("shadow-edit-1", "shadow-edit-2")


def _vars(day):
    return {"as_of": day, "macro_snapshot_id": "m", "credit_tape_id": "c"}


def _ledger(tmp_path, sofr, oas):
    doc = json.loads((stress_engine.LEDGERS / "BLTC.json").read_text())
    doc["sessions"] = {"2026-12-21": {"sofr_pct": 4.0, "hy_oas_bps": 350}, "2026-12-22": {"sofr_pct": sofr, "hy_oas_bps": oas}}
    (tmp_path / "BLTC.json").write_text(json.dumps(doc))
    return tmp_path


@pytest.mark.parametrize("sofr", [3.0, 4.17, 6.5])
def test_engine_matches_the_stress_console(sofr):
    console = _call("capitalStructureStress", {**BLTC, "sofrPct": sofr})
    terms = json.loads((stress_engine.LEDGERS / "BLTC.json").read_text())["terms"]
    out = stress_engine.stress(terms, stress_engine.Decimal(str(sofr)))
    assert out == {"senior_rate_pct": console["credit"]["seniorAprPct"], "dscr": console["credit"]["dscr"],
                   "net_cash_flow": console["netCashFlow"], "enterprise_value": console["enterpriseValue"],
                   "senior_recovery_pct": console["seniorRecoveryPct"], "junior_recovery_pct": console["juniorRecoveryPct"]}


def test_command_prints_one_row_and_fails_closed(capsys):
    assert stress_engine.main(["--ledger", "BLTC-2026-12-23"]) == 0
    out = capsys.readouterr().out
    assert len(out.splitlines()) == 5 and "stress_engine.v1 from ledger sha256:" in out and "0.973x (-0.001)" in out and "[MODEL EST.]" in out
    for bad in ("BLTC-2026-12-24", "BLTC-2026-12-14", "ZZZ-2026-12-23", "../BLTC-2026-12-23"):
        assert stress_engine.main(["--ledger", bad]) == 4


@pytest.mark.parametrize("sofr, oas, shown", [
    (4.09, 364, False), (4.10, 350, True), (3.90, 350, True), (4.0, 365, True), (4.0, 335, True), (4.0, 336, False),
])
def test_edit_1_shows_the_waterfall_only_on_a_large_move(tmp_path, sofr, oas, shown):
    out = render_shadow("ADAM-11", _vars("2026-12-22"), "BLTC-2026-12-22", ["shadow-edit-1"], _ledger(tmp_path, sofr, oas))
    assert ("First-lien recovery" in out["user_prompt"]) is shown
    assert out["shadow_edits"] == {"shadow-edit-1": {"show_waterfall": shown}}


@pytest.mark.parametrize("day, full", [(21, True), (22, False), (23, False), (24, False), (25, True)])
def test_edit_2_follows_the_weekday(day, full):
    ledger = f"BLTC-2026-12-{min(day, 23)}"
    out = render_shadow("ADAM-11", _vars(f"2026-12-{day}"), ledger, ["shadow-edit-2"])
    assert (out["appendix"] is not None) is full
    assert (f"stress_engine --ledger {ledger}" in out["user_prompt"]) is not full


def test_rejects_weekends_stale_or_future_ledgers_and_unknown_edits():
    for day, ledger in (("2026-12-26", "BLTC-2026-12-23"), ("2026-12-30", "BLTC-2026-12-23"), ("2026-12-21", "BLTC-2026-12-23"),
                        ("2026-12-18", "BLTC-2026-12-17")):
        with pytest.raises(ValueError):
            render_shadow("ADAM-11", _vars(day), ledger, BOTH)
    for prompt_id, edits in (("ADAM-11", ["nope"]), ("ADAM-12", BOTH), ("ADAM-11", [])):
        with pytest.raises(KeyError):
            render_shadow(prompt_id, _vars("2026-12-23"), "BLTC-2026-12-23", edits)


def test_live_prompt_is_unchanged_and_edits_stay_shadow_only():
    live = load_prompt_template("ADAM-11", _vars("2026-12-23"))
    assert "Shadow edits" not in live["user_prompt"] and "stress_engine" not in live["user_prompt"]
    out = render_shadow("ADAM-11", _vars("2026-12-23"), "BLTC-2026-12-23", BOTH)
    assert out["user_prompt"].startswith(live["user_prompt"]) and out["system_prompt"] == live["system_prompt"]
    assert out["hitl_required"] and {e.status for e in load_edits().edits} == {"shadow_only"}
