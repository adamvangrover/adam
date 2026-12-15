"""Unit tests for PR-4 adam-os umbrella package (CLI, MCP cartridge tools, harness, kill latch)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _load(name: str, rel: str):
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_manifest_lists_all_8_surfaces():
    cli = _load("adam_os_cli_test", "adam-os/cli.py")
    manifest = cli.load_surface_manifest()
    expected = {"cli", "mcp", "sdk", "ide", "terminal", "streamlit", "harness", "eval"}
    assert expected.issubset(set(manifest["surfaces"].keys()))


def test_cli_verify_and_dry_run():
    cli = _load("adam_os_cli_test2", "adam-os/cli.py")
    assert cli.main(["verify"]) == 0
    assert cli.main(["status"]) == 0
    assert cli.main(["--dry-run", "serve"]) == 0
    assert cli.main(["--dry-run", "mcp"]) == 0
    assert cli.main(["--dry-run", "streamlit", "--explorer"]) == 0


def test_cli_honors_kill_latch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cli = _load("adam_os_cli_test3", "adam-os/cli.py")
    latch = tmp_path / ".adam_halt"
    latch.write_text("HALT", encoding="utf-8")
    monkeypatch.setenv("ADAM_HALT_FILE", str(latch))
    assert cli.main(["verify"]) == 2


def test_cartridge_mcp_tools():
    tools = _load("adam_os_tools_test", "adam-os/mcp/cartridge_tools.py")
    cart = tools.get_cartridge("finance-macro")
    assert cart.get("id") or cart["meta"].get("id")
    assert len(tools.list_skins()) == 5
    smap = tools.get_site_map()
    assert "featured" in smap

    pm = cart["parametricModels"]
    cw = pm.get("creditWaterfall") or {
        "ebitda": pm["dscrWaterfall"]["ebitdaMm"],
        "capex": pm["dscrWaterfall"]["capexMm"],
        "cashTaxes": pm["dscrWaterfall"].get("cashTaxesMm", 0.0),
        "seniorDebt": pm["dscrWaterfall"]["seniorDebtMm"],
        "mezzDebt": pm["dscrWaterfall"]["mezzDebtMm"],
        "sofrPct": pm["dscrWaterfall"]["seniorAprPct"],
        "seniorSpreadBps": 0,
        "mezzCouponPct": pm["dscrWaterfall"]["mezzAprPct"],
        "amortPct": pm["dscrWaterfall"]["seniorAmortPct"],
        "minDscrCovenant": pm["dscrWaterfall"].get("minDscrCovenant", 1.0),
    }
    wf = tools.run_deterministic_math("credit_waterfall", cw)
    assert wf["jsonLogic_version"] == "pdil_v30.next.2026-11-25"
    assert isinstance(wf["result"]["dscr"], (int, float, str))
    if "dscrWaterfall" in pm:
        assert wf["result"]["dscr"] == 1.504
        assert wf["result"]["minDscrCovenant"] == 1.25

    bb = tools.run_deterministic_math("barbell_carry", {"preset": "65_35", "shockBps": 50})
    assert bb["result"]["durationYears"] > 0

    greeks = tools.run_deterministic_math(
        "bsm_greeks",
        {"spot": 6050, "strike": 5800, "rate": 0.0435, "vol": 0.164, "tenorYears": 0.25, "type": "put"},
    )
    assert greeks["result"]["delta"] < 0

    prov = tools.emit_prov_trace("unit-test", wf)
    assert len(prov["@graph"]) == 2
    assert prov["@graph"][0]["@type"] == "prov:Activity"
    assert prov["@graph"][1]["@type"] == "prov:Entity"


def test_harness_runner_and_epistemic_judge(tmp_path: Path):
    runner = _load("adam_os_runner_test", "adam-os/harness/runner.py")
    judge = _load("adam_os_judge_test", "adam-os/harness/llm_judge.py")

    bad = judge.check_epistemic_separation({"tags": ["LIVE_OBSERVED"], "claims_live_for_simulation": True})
    assert not bad["passed"]

    out_jsonl = tmp_path / "results.jsonl"
    out_prov = tmp_path / "prov.json"
    res = runner.run_suite(out_jsonl=out_jsonl, out_prov=out_prov)
    assert res["summary"]["total"] == 8
    assert res["summary"]["passed"] == 8
    assert len(out_jsonl.read_text(encoding="utf-8").strip().splitlines()) == 8
    assert json.loads(out_prov.read_text(encoding="utf-8"))["@graph"][1]["adam:sha256"]
