"""Stress-console kernel functions, anchored to the published BLTC benchmark and hand-computed values."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL = REPO_ROOT / "assets" / "js" / "deterministic-math.js"
BLTC = {"ebitda": 280, "capex": 90, "seniorDebt": 1500, "mezzDebt": 1000, "mezzCouponPct": 5, "amortPct": 1,
        "sofrPct": 4.17, "seniorSpreadBps": 450, "evMultiple": 5}
BARBELL = {"notionalUsdM": 100, "frontWeight": 0.75, "longWeight": 0.25, "frontYieldPct": 4, "longYieldPct": 0,
           "frontDuration": 0.25, "longDuration": 0}


def _node() -> str:
    nvm = sorted((Path.home() / ".nvm" / "versions" / "node").glob("*/bin/node"), reverse=True)
    node = shutil.which("node") or (str(nvm[0]) if nvm else None)
    if not node:
        pytest.skip("node not installed")
    return node


def _call(fn: str, params: dict) -> dict:
    script = f"console.log(JSON.stringify(require({json.dumps(str(KERNEL))}).{fn}({json.dumps(params)})))"
    return json.loads(subprocess.check_output([_node(), "-e", script], text=True))


def test_bltc_benchmark():
    out = _call("capitalStructureStress", BLTC)
    assert out["credit"]["seniorAprPct"] == 8.67
    assert round(out["credit"]["dscr"], 3) == 0.974
    assert out["netCashFlow"] == -5.05
    assert (out["enterpriseValue"], out["seniorRecoveryPct"], out["juniorRecoveryPct"]) == (1400, 93.33, 0)


def test_breakeven_sofr_gives_unit_dscr():
    breakeven = _call("capitalStructureStress", BLTC)["breakevenSofrPct"]
    out = _call("capitalStructureStress", {**BLTC, "sofrPct": breakeven})
    assert out["credit"]["dscr"] == pytest.approx(1.0, abs=1e-4)


def test_exact_breakeven_is_not_a_breach():
    out = _call("capitalStructureStress", {**BLTC, "sofrPct": 3.46, "ebitdaHaircutPct": 2})
    assert (out["credit"]["dscr"], out["netCashFlow"], out["credit"]["breach"]) == (1, 0, False)
    assert _call("capitalStructureStress", {**BLTC, "sofrPct": 3.47, "ebitdaHaircutPct": 2})["credit"]["breach"]


def test_recovery_follows_priority():
    out = _call("capitalStructureStress", {**BLTC, "evMultiple": 10})
    assert (out["seniorRecoveryPct"], out["juniorRecoveryPct"], out["equityValue"]) == (100, 100, 300)
    out = _call("capitalStructureStress", {**BLTC, "evMultiple": 7.5})
    assert (out["seniorRecoveryPct"], out["juniorRecoveryPct"], out["totalRecoveryPct"]) == (100, 60, 84)


def test_barbell_alpha_shock_and_breakeven():
    out = _call("barbellStress", {**BARBELL, "alphaShockPct": -20})
    assert (out["carry"]["annualCarryUsdM"], out["alphaShockPnlUsdM"], out["netUsdM"]) == (3, -5, -2)
    assert out["breakevenAlphaShockPct"] == -12
    assert _call("barbellStress", {**BARBELL, "alphaShockPct": -12})["netUsdM"] == 0
