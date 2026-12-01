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
from src.adam.core.verify import MANIFEST, approval_status, build_manifest, load_manifest, manifest_findings

HOLD, FAIL = 2, 4
DEFAULT_KIT = REPO_ROOT / "reports" / "market_mayhem" / "2026-11-25"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="adam", description="ADAM v30.next control plane")
    sub = parser.add_subparsers(dest="command", required=True)
    sl = sub.add_parser("slice", help="halt latch -> adapters -> PDIL gate -> exit code")
    sl.add_argument("--kit", type=Path, default=DEFAULT_KIT, help="acceptance kit directory")
    sl.add_argument("--profile", default="core", help="adapter profile from config/adapters.yaml")
    sl.add_argument("--json", action="store_true", help="print the machine-readable report")
    ve = sub.add_parser("verify", help="check protected evaluator assets against config/trusted_manifest.json")
    ve.add_argument("--write-manifest", action="store_true", help="regenerate the manifest (reviewed change only)")
    ve.add_argument("--approved-by", help="with --write-manifest: reviewer sign-off after a manual base-branch diff")
    ve.add_argument("--base-ref", help="with --write-manifest: base branch/commit the reviewer diffed against")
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


def _verify(write: bool, approved_by: str | None = None, base_ref: str | None = None) -> int:
    if approved_by and not base_ref:
        print("adam verify: --approved-by requires --base-ref (the revision you diffed against)")
        return FAIL
    if write:
        approval = {"approved_by": approved_by, "base_ref": base_ref,
                    "approved_at": datetime.now(timezone.utc).isoformat()} if approved_by else None
        MANIFEST.write_text(json.dumps(build_manifest(approval=approval), indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
        print(f"adam verify: wrote {MANIFEST.relative_to(REPO_ROOT)}")
    manifest = load_manifest()
    findings = manifest_findings(manifest)
    print(f"  approval: {approval_status(manifest)}")
    for finding in findings:
        print(f"  integrity: {finding}")
    print(f"adam verify: {'FAIL' if findings else 'PASS'} (evaluator_integrity_ok={not findings})")
    return FAIL if findings else 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    latch = FileHaltLatch(REPO_ROOT / ".adam_halt")
    if latch.is_halted():
        print(f"adam: HOLD — {latch.reason()}", file=sys.stderr)
        return HOLD
    if args.command == "halt-status":
        print("adam: kill latch clear")
        return 0
    if args.command == "verify":
        return _verify(args.write_manifest, args.approved_by, args.base_ref)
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
