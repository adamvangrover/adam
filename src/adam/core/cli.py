"""``adam`` CLI. Every command checks the kill latch first. Exit codes: 0 PASS, 2 HOLD, 4 FAIL."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.adam.core.adapters.local import FileHaltLatch
from src.adam.core.adapters.registry import REPO_ROOT, AdapterConfigError, load_adapters
from src.adam.core.slice import KitError, evaluate_kit

HOLD, FAIL = 2, 4
DEFAULT_KIT = REPO_ROOT / "reports" / "market_mayhem" / "2026-11-25"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="adam", description="ADAM v30.next control plane")
    sub = parser.add_subparsers(dest="command", required=True)
    sl = sub.add_parser("slice", help="halt latch -> adapters -> PDIL gate -> exit code")
    sl.add_argument("--kit", type=Path, default=DEFAULT_KIT, help="acceptance kit directory")
    sl.add_argument("--profile", default="core", help="adapter profile from config/adapters.yaml")
    sl.add_argument("--json", action="store_true", help="print the machine-readable report")
    sub.add_parser("halt-status", help="report the kill latch state (exit 2 when set)")
    return parser


def _print(report: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    print(f"adam slice: {report.get('layer0_status')} (exit {report.get('exit_code')})")
    for key in ("issue_id", "jsonLogic_version", "layer1_score", "effective_autonomous_score", "error"):
        if report.get(key) is not None:
            print(f"  {key}: {report[key]}")
    for name, value in (report.get("inputs") or {}).items():
        print(f"  {name}: {value}")
    for violation in report.get("violations") or []:
        print(f"  violation: {violation}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    latch = FileHaltLatch(REPO_ROOT / ".adam_halt")
    if latch.is_halted():
        print(f"adam: HOLD — {latch.reason()}", file=sys.stderr)
        return HOLD
    if args.command == "halt-status":
        print("adam: kill latch clear")
        return 0
    try:
        adapters = load_adapters(args.profile)
        report = evaluate_kit(args.kit.resolve(), adapters["ComputeKernelPort"])
        adapters["AuditSinkPort"].append({
            "event": "adam.slice", "at": datetime.now(timezone.utc).isoformat(),
            "issue_id": report["issue_id"], "layer0_status": report["layer0_status"],
            "jsonLogic_version": report["jsonLogic_version"]})
    except (AdapterConfigError, KitError, KeyError, ValueError, OSError) as exc:
        report = {"layer0_status": "FAIL", "exit_code": FAIL, "error": f"{type(exc).__name__}: {exc}"}
    _print(report, args.json)
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
