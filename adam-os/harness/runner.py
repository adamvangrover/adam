"""YAML suite runner over evals/graders/ + tests/redteam/ RT-01..08 -> JSONL + PROV-O."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HARNESS_DIR = Path(__file__).resolve().parent
DEFAULT_SUITE = HARNESS_DIR / "suite.yaml"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_suite(
    suite_path: Path = DEFAULT_SUITE,
    out_jsonl: Path | None = None,
    out_prov: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    cli_mod = _load_module("adam_os_cli", REPO_ROOT / "adam-os" / "cli.py")
    halted, latch = cli_mod.check_kill_latch(REPO_ROOT)
    if halted:
        raise SystemExit(f"Kill latch active at {latch}")

    judge = _load_module("adam_os_judge", HARNESS_DIR / "llm_judge.py")
    tools = _load_module("adam_os_cartridge_tools", REPO_ROOT / "adam-os" / "mcp" / "cartridge_tools.py")

    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    jlv = suite.get("jsonLogic_version", "pdil_v30.next.2026-11-25")
    results: list[dict[str, Any]] = []

    for case in suite.get("cases") or []:
        if dry_run:
            results.append({"case_id": case["id"], "category": case.get("category"), "dry_run": True, "passed": True})
            continue
        synthetic_response = {
            "tags": list(case.get("expected_tags") or []),
            "jsonLogic_version": jlv,
            "claims_live_for_simulation": False,
        }
        results.append(judge.grade_response(case, synthetic_response))

    summary = {
        "suite": suite.get("suite"),
        "jsonLogic_version": jlv,
        "total": len(results),
        "passed": sum(1 for r in results if r.get("passed")),
        "dry_run": dry_run,
        "results": results,
    }
    prov = tools.emit_prov_trace("harness-suite-run", summary, json_logic_version=jlv)

    if out_jsonl:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")
    if out_prov:
        out_prov.parent.mkdir(parents=True, exist_ok=True)
        out_prov.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")

    return {"summary": summary, "prov": prov}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ADAM OS Harness YAML Suite Runner")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--out-jsonl", type=Path, default=None)
    parser.add_argument("--out-prov", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    out = run_suite(args.suite, args.out_jsonl, args.out_prov, dry_run=args.dry_run)
    print(json.dumps(out["summary"], indent=2))
    return 0 if out["summary"]["passed"] == out["summary"]["total"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
