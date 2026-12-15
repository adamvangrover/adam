"""Contract tests for the ADAM OS unified distribution layer (CLI, SDK, harness, report miner, trading bench)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_mod(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_manifest_lists_expected_surfaces():
    data = yaml.safe_load((REPO_ROOT / "adam-os" / "manifest.yaml").read_text(encoding="utf-8"))
    surfaces = data["surfaces"]
    assert {"cli", "mcp", "sdk", "ide", "terminal", "streamlit", "harness", "eval"}.issubset(set(surfaces.keys()))


def test_sdk_reexports_jules_symbols():
    sdk = _load_mod("adam_os_sdk", "adam-os/sdk/__init__.py")
    for sym in ("JulesAgent", "JulesEngine", "JulesConfig", "JulesMemoryManager", "JulesToolRegistry"):
        assert hasattr(sdk, sym)


def test_cli_kill_latch_gates_new_subcommands(tmp_path: Path):
    halt = tmp_path / ".adam_halt"
    halt.write_text("maintenance\n", encoding="utf-8")
    env = os.environ.copy()
    env["ADAM_HALT_FILE"] = str(halt)
    for subcmd in (["list"], ["doctor"], ["benchmark", "--smoke"]):
        proc = subprocess.run(
            [sys.executable, "-m", "src.adam.core.cli", *subcmd],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, f"Expected HOLD (2) for {subcmd}, got {proc.returncode}"


def test_corpus_miner_and_trading_benchmark(tmp_path: Path):
    miner = _load_mod("adam_corpus_miner_test", "adam-os/harness/corpus_miner.py")
    manifest = miner.mine_corpus(tmp_path / "corpus")
    assert manifest["fixturesCount"] >= 50
    assert manifest["dpoPairsCount"] >= 50
    assert "REDACTED_EMAIL" in miner.scrub_text("contact trader@firm.com now")

    tb = _load_mod("adam_trading_bench_test", "adam-os/harness/trading_benchmark.py")
    rep = tb.run_benchmark(smoke=True, out_dir=tmp_path / "bench")
    assert rep["passed"] is True
    assert (tmp_path / "bench" / "trading_benchmark.prov.jsonld").is_file()


def test_harness_smoke_emits_jsonl_and_provo(tmp_path: Path):
    harness = _load_mod("adam_harness_test", "adam-os/harness/harness.py")
    rc, out_dir = harness.run_suite("smoke", runs_root=tmp_path)
    assert rc == 0 and out_dir is not None
    assert (out_dir / "results.jsonl").is_file()
    assert (out_dir / "eval_traces.json").is_file()
    assert (out_dir / "prov_trace.jsonld").is_file()
    prov = json.loads((out_dir / "prov_trace.jsonld").read_text(encoding="utf-8"))
    assert prov["@graph"][1]["adam:sha256"]
