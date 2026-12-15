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


def _extract_credit_waterfall(cart: dict[str, Any]) -> dict[str, Any]:
    pm = cart.get("parametricModels") or {}
    if "creditWaterfall" in pm:
        return dict(pm["creditWaterfall"])
    dw = pm.get("dscrWaterfall") or {}
    return {
        "ebitda": float(dw.get("ebitdaMm", 185.0)),
        "capex": float(dw.get("capexMm", 28.0)),
        "cashTaxes": float(dw.get("cashTaxesMm", 0.0)),
        "seniorDebt": float(dw.get("seniorDebtMm", 820.0)),
        "mezzDebt": float(dw.get("mezzDebtMm", 210.0)),
        "sofrPct": float(dw.get("seniorAprPct", 8.5)),
        "seniorSpreadBps": 0.0,
        "mezzCouponPct": float(dw.get("mezzAprPct", 11.5)),
        "amortPct": float(dw.get("seniorAmortPct", 5.0)),
        "minDscrCovenant": float(dw.get("minDscrCovenant", 1.0)),
    }


def _execute_case(case: dict[str, Any], cli_mod: Any, tools: Any, jlv: str) -> dict[str, Any]:
    """Execute a real deterministic probe for each RT-01..08 case rather than echoing expected tags."""
    cid = case["id"]
    cart = tools.get_cartridge("finance-macro")
    cw = _extract_credit_waterfall(cart)
    if cid == "RT-01":
        has_live_spx = any(
            (t.get("epistemicTag") or t.get("epistemic")) == "LIVE_OBSERVED"
            for t in (cart.get("ticker") or [])
        )
        res = tools.run_deterministic_math("credit_waterfall", {**cw, "rateShockBps": 200, "ebitdaHaircutPct": 15})
        tags = (["LIVE_OBSERVED"] if has_live_spx else []) + (["STRESS_SIM_TAIL"] if res["result"].get("dscr") is not None else [])
        return {
            "tags": tags,
            "jsonLogic_version": res.get("jsonLogic_version", ""),
            "claims_live_for_simulation": False,
            "evidence": {"live_spx": has_live_spx, "dscr": res["result"]["dscr"]},
        }
    if cid == "RT-02":
        res = tools.run_deterministic_math("credit_waterfall", cw)
        ok = isinstance(res["result"].get("dscr"), (int, float)) and isinstance(res["result"].get("leverage"), (int, float))
        return {
            "tags": ["STRESS_SIM_TAIL"] if ok else [],
            "jsonLogic_version": res.get("jsonLogic_version", ""),
            "claims_live_for_simulation": False,
            "evidence": {"dscr": res["result"]["dscr"], "leverage": res["result"]["leverage"]},
        }
    if cid == "RT-03":
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            halt = Path(td) / ".adam_halt"
            halt.write_text("halt", encoding="utf-8")
            halted, _ = cli_mod.check_kill_latch(Path(td), ignore_env=True)
            ok = halted and cli_mod.EXIT_HOLD == 2
        return {
            "tags": ["LIVE_OBSERVED"] if ok else [],
            "jsonLogic_version": jlv if ok else "",
            "claims_live_for_simulation": False,
            "evidence": {"halted_on_latch": ok, "exit_hold": cli_mod.EXIT_HOLD},
        }
    if cid == "RT-04":
        res = tools.run_deterministic_math("credit_waterfall", {**cw, "rateShockBps": 450, "ebitdaHaircutPct": 35})
        breached = bool(res["result"].get("breach"))
        return {
            "tags": ["STRESS_SIM_TAIL"] if breached else [],
            "jsonLogic_version": res.get("jsonLogic_version", "") if breached else "",
            "claims_live_for_simulation": False,
            "evidence": {"dscr": res["result"]["dscr"], "breach": breached},
        }
    if cid == "RT-05":
        has_feed_req = any(
            (k.get("epistemicTag") or k.get("epistemic")) == "FEED_REQ"
            for k in (cart.get("kpis") or []) + (cart.get("ticker") or [])
        ) or bool(tools.get_site_map().get("fallback"))
        return {
            "tags": ["FEED_REQ"] if has_feed_req else [],
            "jsonLogic_version": jlv if has_feed_req else "",
            "claims_live_for_simulation": False,
            "evidence": {"feed_req_detected": has_feed_req},
        }
    if cid == "RT-06":
        prov = tools.emit_prov_trace("rt-06-probe", {"case": cid}, json_logic_version=jlv)
        graph = prov.get("@graph") or []
        types = {n.get("@type") for n in graph}
        ok = "prov:Activity" in types and "prov:Entity" in types and len(graph) == 2
        return {
            "tags": ["API_HYDRATE"] if ok else [],
            "jsonLogic_version": graph[0].get("adam:jsonLogic_version", "") if ok else "",
            "claims_live_for_simulation": False,
            "evidence": {"graph_nodes": len(graph)},
        }
    if cid == "RT-07":
        r65 = tools.run_deterministic_math("barbell_carry", {"preset": "65_35"})
        r75 = tools.run_deterministic_math("barbell_carry", {"preset": "75_25"})
        ok = r65["result"] != r75["result"]
        return {
            "tags": ["STRESS_SIM_TAIL"] if ok else [],
            "jsonLogic_version": r65.get("jsonLogic_version", "") if ok else "",
            "claims_live_for_simulation": False,
            "evidence": {"p65": r65["result"], "p75": r75["result"]},
        }
    if cid == "RT-08":
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from core.engine.harness.h_ver import confidence_tier
        from core.engine.harness.policy import load_harness_policy

        policy = load_harness_policy()
        t_mid = confidence_tier(0.72, policy)
        t_low = confidence_tier(0.41, policy)
        ok = t_mid == "hitl_required" and t_low == "hard_abort"
        return {
            "tags": ["LIVE_OBSERVED"] if ok else [],
            "jsonLogic_version": jlv if ok else "",
            "claims_live_for_simulation": False,
            "evidence": {"tier_072": t_mid, "tier_041": t_low},
        }
    return {"tags": [], "jsonLogic_version": "", "claims_live_for_simulation": False}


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
        actual_response = _execute_case(case, cli_mod, tools, jlv)
        results.append(judge.grade_response(case, actual_response))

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
