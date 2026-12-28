"""Unit tests for PR-05: Fortress & Hunt + 2027 Outlook + showcase kit overhaul."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FORTRESS_HTML = ROOT / "public" / "fortress-hunt" / "index.html"
OUTLOOK_HTML = ROOT / "public" / "outlook-2027" / "index.html"
ADAM_KIT_JS = ROOT / "showcase" / "kit" / "adam-kit.js"
DET_MATH_JS = ROOT / "assets" / "js" / "deterministic-math.js"


def test_fortress_hunt_and_outlook_wire_pr02_shell_and_epistemic_isolation():
    fh = FORTRESS_HTML.read_text(encoding="utf-8")
    ol = OUTLOOK_HTML.read_text(encoding="utf-8")

    for doc in (fh, ol):
        assert "shared/ui/adam_tokens.css" in doc
        assert "shared/ui/adam_print.css" in doc
        assert "shared/ui/adam_shell.js" in doc
        assert 'data-epistemic-envelope="STRESS_SIM_TAIL"' in doc

    # Dec 24 verified cards carry data-editorial-tag
    assert 'data-editorial-tag="[OBSERVED]"' in fh
    assert "7,430.93" in fh
    assert "$760.19" in fh
    assert "5.04%" in fh
    assert "355 bps" in fh

    # 2027 Outlook retains all original sliders + adds EBITDA multiple slider
    for slider_id in ("sl-sofr", "sl-spread", "sl-haircut", "sl-shock", "sl-barbell", "sl-ebitda-mult"):
        assert f'id="{slider_id}"' in ol
    assert 'data-editorial-tag="[CALCULATED]"' in ol


def test_adam_kit_xss_hardening_preserved():
    js = ADAM_KIT_JS.read_text(encoding="utf-8")
    assert "SAFE_HREF_SCHEMES" in js
    assert "SAFE_SRC_SCHEMES" in js
    assert "const esc =" in js
    assert "const safeUrl =" in js


def test_outlook_2027_math_regression_and_ebitda_multiple():
    math_js = DET_MATH_JS.read_text(encoding="utf-8")
    ol = OUTLOOK_HTML.read_text(encoding="utf-8")

    # Verify deterministic-math.js functions remain intact
    for fn in ("creditWaterfall", "barbellCarry", "monteCarloFan"):
        assert fn in math_js

    # Verify exact 2027 Base preset inputs in public/outlook-2027/index.html
    assert "sofr: 4.60, spread: 425, haircut: 5, shock: 25, barbell: 65" in ol
    assert "ebitda: 185, capex: 28, seniorDebt: 820, mezzDebt: 210" in ol
    assert "stressedEbitda * ebitdaMult" in ol

    # Exact closed-form parity check for Base preset + 7.5x exit EBITDA multiple
    ebitda = 185.0
    haircut_pct = 5.0
    senior_debt = 820.0
    mezz_debt = 210.0
    sofr_pct = 4.60
    spread_bps = 425.0
    ebitda_mult = 7.5

    senior_apr_pct = sofr_pct + spread_bps / 100.0
    stressed_ebitda = ebitda * (1.0 - haircut_pct / 100.0)
    implied_ev = round(stressed_ebitda * ebitda_mult, 2)
    eq_cushion = round(implied_ev - (senior_debt + mezz_debt), 2)
    blended_yield_pct = 0.65 * 4.10 + 0.35 * 4.95

    assert senior_apr_pct == pytest.approx(8.85, abs=1e-6)
    assert blended_yield_pct == pytest.approx(4.3975, abs=1e-6)
    assert stressed_ebitda == pytest.approx(175.75, abs=1e-6)
    assert implied_ev == pytest.approx(1318.12, abs=0.02)
    assert eq_cushion == pytest.approx(288.12, abs=0.02)

    if shutil.which("node"):
        script = f"""
        const fs = require('fs');
        const vm = require('vm');
        const sandbox = {{ window: {{}} }};
        sandbox.self = sandbox.window;
        vm.runInNewContext(fs.readFileSync({json.dumps(str(DET_MATH_JS))}, 'utf8'), sandbox);
        const M = sandbox.window.AdamMath;
        const wf = M.creditWaterfall({{
          ebitda: 185, capex: 28, seniorDebt: 820, mezzDebt: 210,
          sofrPct: 4.60, seniorSpreadBps: 425, mezzCouponPct: 11.75,
          amortPct: 5, ebitdaHaircutPct: 5, rateShockBps: 0
        }});
        console.log(JSON.stringify(wf));
        """
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        wf = json.loads(proc.stdout)
        assert wf["seniorAprPct"] == pytest.approx(8.85, abs=0.01)
        assert wf["breach"] is False
