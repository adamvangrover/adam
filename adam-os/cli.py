"""ADAM OS Umbrella CLI — thin dispatcher honoring kill latch & trusted manifest gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.yaml"
TRUSTED_MANIFEST_PATH = REPO_ROOT / "config" / "trusted_manifest.json"

EXIT_PASS = 0
EXIT_HOLD = 2
EXIT_FAIL = 4

SURFACE_DISPATCH: dict[str, list[str]] = {
    "serve": [sys.executable, "services/webapp/api.py"],
    "mcp": [sys.executable, "server/mcp_server.py"],
    "ide": [sys.executable, "src/jules/ide/server.py"],
    "streamlit": [sys.executable, "-m", "streamlit", "run", "app.py"],
    "eval": [sys.executable, "tests/evals/run_accuracy.py"],
    "bundle": [sys.executable, "scripts/build_adam.py"],
    "harness": [sys.executable, "adam-os/harness/runner.py"],
}


def check_kill_latch(repo_root: Path = REPO_ROOT) -> tuple[bool, Path]:
    """Return (halted, path) for .adam_halt or ADAM_HALT_FILE."""
    env_path = os.environ.get("ADAM_HALT_FILE")
    latch = Path(env_path) if env_path else repo_root / ".adam_halt"
    return latch.exists(), latch


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_trusted_manifest(
    repo_root: Path = REPO_ROOT,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 hashes of protected assets & PDIL rulesets in config/trusted_manifest.json."""
    mpath = manifest_path or (repo_root / "config" / "trusted_manifest.json")
    if not mpath.exists():
        return {"ok": False, "error": f"Trusted manifest missing: {mpath}", "mismatches": []}

    data = json.loads(mpath.read_text(encoding="utf-8"))
    mismatches: list[dict[str, str]] = []
    checked = 0

    for rel_path, expected in (data.get("assets") or {}).items():
        target = repo_root / rel_path
        checked += 1
        if not target.exists():
            mismatches.append({"path": rel_path, "reason": "missing"})
            continue
        actual = _sha256_file(target)
        if actual != expected:
            mismatches.append({"path": rel_path, "reason": "digest_mismatch"})

    for rule_id, meta in (data.get("pdil_rulesets") or {}).items():
        rel_path = meta.get("path", "")
        expected = meta.get("sha256", "")
        target = repo_root / rel_path
        checked += 1
        if not target.exists():
            mismatches.append({"path": rel_path, "rule": rule_id, "reason": "missing"})
            continue
        actual = _sha256_file(target)
        if actual != expected:
            mismatches.append({"path": rel_path, "rule": rule_id, "reason": "sha256_mismatch"})

    return {
        "ok": len(mismatches) == 0,
        "checked": checked,
        "manifest_version": data.get("manifest_version"),
        "mismatches": mismatches,
    }


def load_surface_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adam-os",
        description="ADAM OS Umbrella CLI (honors .adam_halt kill latch and trusted_manifest.json gate)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print resolved command without executing")
    parser.add_argument("--skip-manifest-gate", action="store_true", help="Skip trusted manifest check (dev only)")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("serve", "mcp", "ide", "eval", "bundle", "harness"):
        p = sub.add_parser(name, help=f"Dispatch to {name} surface")
        p.add_argument("extra_args", nargs=argparse.REMAINDER, help="Arguments forwarded to underlying entrypoint")

    p_st = sub.add_parser("streamlit", help="Launch Streamlit app or shared cartridge explorer")
    p_st.add_argument("--explorer", action="store_true", help="Run adam-os/streamlit/cartridge_explorer.py")
    p_st.add_argument("extra_args", nargs=argparse.REMAINDER)

    sub.add_parser("verify", help="Verify kill latch and config/trusted_manifest.json SHA-256 hashes")
    sub.add_parser("status", help="Show registered surfaces from adam-os/manifest.yaml")
    return parser


def main(argv: list[str] | None = None, repo_root: Path = REPO_ROOT) -> int:
    halted, latch_path = check_kill_latch(repo_root)
    if halted:
        print(json.dumps({"status": "HOLD", "reason": f"Kill latch active at {latch_path}"}), file=sys.stderr)
        return EXIT_HOLD

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify":
        report = verify_trusted_manifest(repo_root)
        summary = {
            "ok": report["ok"],
            "checked": report.get("checked", 0),
            "manifest_version": report.get("manifest_version"),
            "mismatch_count": len(report.get("mismatches") or []),
            "mismatched_paths": [m.get("path") for m in (report.get("mismatches") or [])],
        }
        print(json.dumps(summary, indent=2))
        return EXIT_PASS if report["ok"] else EXIT_FAIL

    if args.command == "status":
        manifest = load_surface_manifest()
        surfaces = {
            k: {"entrypoint": v.get("entrypoint"), "exists": (repo_root / str(v.get("entrypoint", ""))).exists()}
            for k, v in (manifest.get("surfaces") or {}).items()
        }
        print(json.dumps({"version": manifest.get("version"), "surfaces": surfaces}, indent=2))
        return EXIT_PASS

    if not args.skip_manifest_gate:
        report = verify_trusted_manifest(repo_root)
        if not report["ok"]:
            print(
                json.dumps(
                    {
                        "status": "FAIL",
                        "gate": "trusted_manifest",
                        "mismatch_count": len(report.get("mismatches") or []),
                    }
                ),
                file=sys.stderr,
            )
            return EXIT_FAIL

    if args.command == "streamlit" and getattr(args, "explorer", False):
        cmd = [sys.executable, "-m", "streamlit", "run", "adam-os/streamlit/cartridge_explorer.py"]
    else:
        cmd = list(SURFACE_DISPATCH[args.command])

    extra = list(getattr(args, "extra_args", []) or [])
    if extra and extra[0] == "--":
        extra = extra[1:]
    cmd.extend(extra)

    if args.dry_run:
        print(json.dumps({"dry_run": True, "command": cmd, "cwd": str(repo_root)}))
        return EXIT_PASS

    completed = subprocess.run(cmd, cwd=str(repo_root), check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
