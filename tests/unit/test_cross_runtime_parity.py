"""Cross-runtime parity tests: Node assets/js/{deterministic-math,prov}.js vs Python adam-os/mcp/cartridge_tools.py."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MCP_PATH = REPO_ROOT / "adam-os" / "mcp" / "cartridge_tools.py"


def _load_mcp():
    spec = importlib.util.spec_from_file_location("adam_cartridge_tools", MCP_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _find_node() -> str | None:
    node = shutil.which("node")
    if node:
        return node
    nvm = sorted((Path.home() / ".nvm" / "versions" / "node").glob("*/bin/node"), reverse=True)
    return str(nvm[0]) if nvm else None


def test_mcp_tools_list_and_stdio_rpc():
    proc = subprocess.run(
        [sys.executable, str(MCP_PATH)],
        input=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    resp = json.loads(proc.stdout.strip())
    names = {t["name"] for t in resp["result"]["tools"]}
    assert names == {
        "get_cartridge",
        "list_skins",
        "get_site_map",
        "run_deterministic_math",
        "emit_prov_trace",
    }


def test_mcp_cartridge_and_skins():
    mcp = _load_mcp()
    cart = mcp.get_cartridge("finance-macro")
    assert cart["id"] == "finance-macro"
    assert len(cart["kpis"]) == 6
    skins = mcp.list_skins()
    assert skins["count"] == 5


def test_python_js_deterministic_math_and_prov_parity():
    node = _find_node()
    if not node:
        pytest.skip("node not installed")
    mcp = _load_mcp()

    wf_params = {
        "ebitda": 180,
        "capex": 30,
        "seniorDebt": 500,
        "mezzDebt": 150,
        "sofrPct": 4.35,
        "seniorSpreadBps": 425,
        "mezzCouponPct": 11.5,
        "amortPct": 5,
        "ebitdaHaircutPct": 15,
        "rateShockBps": 150,
    }
    bb_params = {
        "notionalUsdM": 100,
        "frontWeight": 0.65,
        "longWeight": 0.35,
        "frontYieldPct": 4.5,
        "longYieldPct": 4.75,
        "frontDuration": 0.5,
        "longDuration": 16.2,
        "shockBps": 75,
    }
    bsm_params = {"spot": 100, "strike": 105, "rate": 0.045, "vol": 0.28, "tenorYears": 0.5, "type": "call"}

    js_script = f"""
const m = require({json.dumps(str(REPO_ROOT / 'assets/js/deterministic-math.js'))});
const p = require({json.dumps(str(REPO_ROOT / 'assets/js/prov.js'))});
const out = {{
  wf: m.creditWaterfall({json.dumps(wf_params)}),
  bb: m.barbellCarry({json.dumps(bb_params)}),
  bsm: m.bsmGreeks({json.dumps(bsm_params)}),
  trace: p.emitTrace({{
    activity: 'parity-check',
    agent: 'adam-os-mcp',
    inputs: {json.dumps(wf_params)},
    outputs: m.creditWaterfall({json.dumps(wf_params)}),
    epistemicTag: 'STRESS_SIM_TAIL',
    deterministic: true
  }})
}};
console.log(JSON.stringify(out));
"""
    js_out = json.loads(subprocess.check_output([node, "-e", js_script], text=True))

    py_wf = mcp.run_deterministic_math("creditWaterfall", wf_params)
    py_bb = mcp.run_deterministic_math("barbellCarry", bb_params)
    py_bsm = mcp.run_deterministic_math("bsmGreeks", bsm_params)
    py_trace = mcp.emit_prov_trace({
        "activity": "parity-check",
        "agent": "adam-os-mcp",
        "inputs": wf_params,
        "outputs": py_wf,
        "epistemicTag": "STRESS_SIM_TAIL",
        "deterministic": True,
    })

    assert py_wf == js_out["wf"]
    assert py_bb == js_out["bb"]
    assert py_bsm == js_out["bsm"]
    assert py_trace["@id"] == js_out["trace"]["@id"]
    assert py_trace["adam:sha256"] == js_out["trace"]["@graph"][3]["adam:sha256"]
