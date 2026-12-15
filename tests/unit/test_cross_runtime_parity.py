"""Cross-runtime parity tests: Node assets/js/deterministic-math.js vs Python adam-os/mcp/cartridge_tools.py."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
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


def test_mcp_cartridge_and_skins():
    mcp = _load_mcp()
    cart = mcp.get_cartridge("finance-macro")
    assert cart["id"] == "finance-macro"
    assert len(cart["kpis"]) == 6
    assert len(mcp.list_skins()) == 5


def test_python_js_bsm_greeks_and_prov_parity():
    node = _find_node()
    if not node:
        pytest.skip("node not installed")
    mcp = _load_mcp()

    bsm_params = {"spot": 100, "strike": 105, "rate": 0.045, "vol": 0.28, "tenorYears": 0.5, "type": "call"}
    js_script = f"""
const m = require({json.dumps(str(REPO_ROOT / 'assets/js/deterministic-math.js'))});
console.log(JSON.stringify(m.bsmGreeks({json.dumps(bsm_params)})));
"""
    js_bsm = json.loads(subprocess.check_output([node, "-e", js_script], text=True))
    py_bsm = mcp.run_deterministic_math("bsm_greeks", bsm_params)["result"]

    assert abs(py_bsm["price"] - js_bsm["price"]) < 1e-2
    assert abs(py_bsm["delta"] - js_bsm["delta"]) < 1e-3
    assert abs(py_bsm["gamma"] - js_bsm["gamma"]) < 1e-3
    assert abs(py_bsm["vega"] - js_bsm["vega"]) < 1e-3

    prov = mcp.emit_prov_trace("parity-check", py_bsm)
    assert prov["@graph"][1]["adam:sha256"]
