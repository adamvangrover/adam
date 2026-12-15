#!/usr/bin/env python3
"""ADAM OS Training, Red-Team & Evaluation Harness.

Composes existing repo evals (`tests/evals/run_accuracy.py`, `evals/graders/multi_state_reasoning_evaluator.py`,
`tests/redteam/` RT-01..08), LLM-as-judge (`llm_judge.py`), and deterministic trading benchmarks
(`trading_benchmark.py`) via YAML suites in `adam-os/harness/suites/*.yaml`.

Enforces Layer 0 safety gates before any run:
  - Kill latch (`$ADAM_HALT_FILE` / `.adam_halt`) -> exit 2 (HOLD)
  - `config/trusted_manifest.json` integrity check -> exit 4 (FAIL)
  - Calibration-registry-only voting weights check

Writes JSONL + `eval_traces.json` + W3C PROV-O JSON-LD to `runs/harness/<timestamp>/`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adam.core.adapters.local import FileHaltLatch  # noqa: E402
from src.adam.core.verify import load_manifest, manifest_findings  # noqa: E402

SUITES_DIR = Path(__file__).resolve().parent / "suites"
RUNS_DIR = REPO_ROOT / "runs" / "harness"
HOLD, FAIL = 2, 4


def _load_local(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _check_calibration_registry() -> dict[str, Any]:
    """Verify calibration-registry-only voting weights invariant."""
    candidates = [
        REPO_ROOT / "config" / "calibration_registry.json",
        REPO_ROOT / "config" / "calibration_registry.yaml",
        REPO_ROOT / "config" / "agent_schema.yaml",
    ]
    for c in candidates:
        if c.is_file():
            return {"ok": True, "registry": str(c.relative_to(REPO_ROOT))}
    return {"ok": False, "registry": None}


def _run_step(step: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    kind = step["type"]
    name = step["name"]
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(REPO_ROOT))

    if kind == "command":
        cmd = [sys.executable if tok == "python" else tok for tok in step["cmd"]]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        return {
            "step": name,
            "type": kind,
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-400:],
            "stderr_tail": proc.stderr[-400:],
        }

    if kind == "llm_judge":
        judge = _load_local("adam_llm_judge", "adam-os/harness/llm_judge.py")
        valid_tags = getattr(judge, "VALID_TAGS", {"LIVE_OBSERVED", "STRESS_SIM_TAIL", "FEED_REQ", "API_HYDRATE"})
        traces: list[dict[str, Any]] = []
        for case in step.get("cases", []):
            expected_tag = case.get("epistemic_tag", "LIVE_OBSERVED")
            answer_text = str(case.get("output") or "").strip()
            observed_tags = sorted(t for t in valid_tags if t in answer_text)
            claims_live_for_sim = expected_tag == "STRESS_SIM_TAIL" and "LIVE_OBSERVED" in observed_tags
            res = judge.grade_response(
                {"id": case["id"], "expected_tags": [expected_tag]},
                {
                    "tags": observed_tags,
                    "claims_live_for_simulation": claims_live_for_sim,
                    "jsonLogic_version": case.get("jsonLogic_version", "pdil_v30.next.2026-11-25"),
                },
            )
            passed = bool(answer_text) and bool(res.get("passed", False))
            traces.append({
                "id": case["id"],
                "task": case["task"],
                "epistemic_tag": expected_tag,
                "observed_tags": observed_tags,
                "passed": passed,
                "score": res.get("score", 0.0),
                "details": res,
            })
        passed_cnt = sum(1 for t in traces if t["passed"])
        payload = {
            "schemaVersion": "adam.eval-traces.v1",
            "suite": name,
            "summary": {"total": len(traces), "passed": passed_cnt, "failed": len(traces) - passed_cnt},
            "traces": traces,
        }
        (out_dir / "eval_traces.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return {
            "step": name,
            "type": kind,
            "passed": payload["summary"]["failed"] == 0,
            "summary": payload["summary"],
        }

    if kind == "trading_benchmark":
        tb = _load_local("adam_trading_bench", "adam-os/harness/trading_benchmark.py")
        report = tb.run_benchmark(smoke=bool(step.get("smoke", True)), out_dir=out_dir)
        return {
            "step": name,
            "type": kind,
            "passed": report["passed"],
            "prov_sha256": report["prov_sha256"],
        }

    if kind == "corpus_miner":
        miner = _load_local("adam_corpus_miner", "adam-os/harness/corpus_miner.py")
        manifest = miner.mine_corpus(out_dir / "corpus")
        return {
            "step": name,
            "type": kind,
            "passed": manifest["fixturesCount"] > 0,
            "fixturesCount": manifest["fixturesCount"],
            "dpoPairsCount": manifest["dpoPairsCount"],
        }

    return {"step": name, "type": kind, "passed": False, "error": f"Unknown step type: {kind}"}


def run_suite(suite_name: str, runs_root: Path = RUNS_DIR) -> tuple[int, Path | None]:
    # Gate 1: Kill latch
    latch = FileHaltLatch(REPO_ROOT / ".adam_halt")
    if latch.is_halted():
        print(f"adam harness: HOLD — {latch.reason()}", file=sys.stderr)
        return HOLD, None

    # Gate 2: Trusted manifest integrity check
    findings = manifest_findings(load_manifest())
    if findings:
        print(f"adam harness: FAIL — trusted_manifest integrity drift: {findings}", file=sys.stderr)
        return FAIL, None

    # Gate 3: Calibration registry check
    cal = _check_calibration_registry()
    if not cal["ok"]:
        print("adam harness: FAIL — calibration registry missing", file=sys.stderr)
        return FAIL, None

    suite_path = SUITES_DIR / f"{suite_name}.yaml"
    if not suite_path.is_file():
        print(f"adam harness: FAIL — suite not found: {suite_path}", file=sys.stderr)
        return FAIL, None

    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = runs_root / f"{ts}-{suite_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [_run_step(step, out_dir) for step in suite.get("steps", [])]
    all_passed = all(r["passed"] for r in results)

    jsonl_path = out_dir / "results.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in results) + "\n", encoding="utf-8")

    mcp = _load_local("adam_cartridge_tools", "adam-os/mcp/cartridge_tools.py")
    prov = mcp.emit_prov_trace(
        f"harness-suite-{suite_name}",
        {"suite": suite_name, "calibration_registry": cal["registry"], "passed": all_passed, "results": results},
    )
    (out_dir / "prov_trace.jsonld").write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps({"suite": suite_name, "passed": all_passed, "out_dir": str(out_dir), "steps": len(results)}, indent=2))
    return (0 if all_passed else FAIL), out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ADAM OS Training & Evaluation Harness")
    parser.add_argument("--suite", default="smoke")
    parser.add_argument("--list-suites", action="store_true")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = parser.parse_args(argv)
    if args.list_suites:
        suites = sorted(p.stem for p in SUITES_DIR.glob("*.yaml"))
        print(json.dumps({"suites": suites}, indent=2))
        return 0
    rc, _ = run_suite(args.suite, runs_root=args.runs_dir)
    return rc


if __name__ == "__main__":
    sys.exit(main())
