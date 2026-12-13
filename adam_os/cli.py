"""ADAM OS Umbrella CLI (Path A) — thin dispatcher honoring kill latch & trusted manifest gate."""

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
MANIFEST_PATH = REPO_ROOT / "adam-os" / "manifest.yaml"

EXIT_PASS = 0
EXIT_HOLD = 2
EXIT_FAIL = 4

PROTECTED_ASSETS = (
    "core/engine/harness/h_ctrl.py",
    "core/engine/harness/h_ver.py",
    "core/engine/harness/policy.py",
    "schemas/calibration_registry.json",
    "src/adam/core/consensus.py",
    "src/adam/core/slice.py",
    "src/adam/core/verify.py",
)
PDIL_RULESETS = ("reports/market_mayhem/2026-11-25/pdil_v30_next.json",)

SURFACE_DISPATCH: dict[str, list[str]] = {
    "serve": [sys.executable, "-m", "services.webapp.api"],
    "mcp": [sys.executable, "server/mcp_server.py"],
    "streamlit": [sys.executable, "-m", "streamlit", "run", "app.py"],
    "eval": [sys.executable, "tests/evals/run_accuracy.py"],
    "bundle": [sys.executable, "scripts/build_adam.py"],
    "harness": [sys.executable, "adam-os/harness/runner.py"],
}


def check_kill_latch(repo_root: Path = REPO_ROOT, *, ignore_env: bool = False) -> tuple[bool, Path]:
    """Return (halted, path) for .adam_halt or ADAM_HALT_FILE."""
    env_path = None if ignore_env else os.environ.get("ADAM_HALT_FILE")
    latch = Path(env_path) if env_path else repo_root / ".adam_halt"
    return latch.exists(), latch


def _file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_trusted_manifest(
    repo_root: Path = REPO_ROOT,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Verify mandatory protected assets & PDIL rulesets BEFORE importing any pinned module."""
    mpath = manifest_path or (repo_root / "config" / "trusted_manifest.json")
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = None

    if not isinstance(manifest, dict) or manifest.get("algorithm") != "sha256":
        return {"ok": False, "checked": 0, "finding_count": 1, "findings": ["trusted manifest missing or unreadable"]}

    assets = manifest.get("assets") or {}
    findings: list[str] = []
    for rel in PROTECTED_ASSETS:
        if rel not in assets:
            findings.append(f"protected asset not pinned: {rel}")
            continue
        target = repo_root / rel
        if not target.is_file():
            findings.append(f"protected asset missing: {rel}")
        elif _file_digest(target) != assets[rel]:
            findings.append(f"protected asset digest mismatch: {rel}")
    for rel in sorted(set(assets) - set(PROTECTED_ASSETS)):
        findings.append(f"unexpected manifest asset: {rel}")

    rulesets = manifest.get("pdil_rulesets") or {}
    for rel in PDIL_RULESETS:
        target = repo_root / rel
        if not target.is_file():
            findings.append(f"PDIL ruleset missing: {rel}")
            continue
        try:
            ver = json.loads(target.read_text(encoding="utf-8")).get("jsonLogic_version")
        except (OSError, ValueError):
            findings.append(f"PDIL ruleset unreadable: {rel}")
            continue
        pinned = rulesets.get(ver) if isinstance(rulesets, dict) else None
        if not isinstance(pinned, dict) or pinned.get("path") != rel:
            findings.append(f"PDIL ruleset not pinned: {rel}")
        elif _file_digest(target) != pinned.get("sha256"):
            findings.append(f"pinned PDIL ruleset digest mismatch: {rel}")

    return {
        "ok": len(findings) == 0,
        "checked": len(PROTECTED_ASSETS) + len(PDIL_RULESETS),
        "finding_count": len(findings),
        "findings": findings,
    }


def load_surface_manifest(path: Path | None = None) -> dict[str, Any] | None:
    candidates = [path] if path is not None else [MANIFEST_PATH, Path.cwd() / "adam-os" / "manifest.yaml"]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
    return None


LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _build_ide_command(extra_args: list[str]) -> list[str]:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    ns, _ = p.parse_known_args(extra_args)
    if ns.host not in LOOPBACK_HOSTS:
        raise ValueError(f"Refusing to bind unauthenticated IDE server to non-loopback host: {ns.host}")
    code = (
        "from src.jules.ide.server import run_server; "
        f"run_server(host={ns.host!r}, port={ns.port!r})"
    )
    return [sys.executable, "-c", code]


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

    sub.add_parser("verify", help="Verify kill latch and config/trusted_manifest.json integrity")
    sub.add_parser("status", help="Show registered surfaces from adam-os/manifest.yaml")
    return parser


def main(argv: list[str] | None = None, repo_root: Path = REPO_ROOT) -> int:
    halted, _latch_path = check_kill_latch(repo_root)
    if halted:
        print(json.dumps({"status": "HOLD", "reason": "Kill latch active"}), file=sys.stderr)
        return EXIT_HOLD

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify":
        report = verify_trusted_manifest(repo_root)
        status = "PASS" if report["ok"] else "FAIL"
        checked = int(report.get("checked", 0))
        finding_count = int(report.get("finding_count", 0))
        print(f'{{"ok": {str(report["ok"]).lower()}, "status": "{status}", "checked": {checked}, "finding_count": {finding_count}}}')
        return EXIT_PASS if report["ok"] else EXIT_FAIL

    if args.command == "status":
        manifest = load_surface_manifest()
        if manifest is None:
            print(json.dumps({"status": "FAIL", "reason": "Surface registry adam-os/manifest.yaml not found"}), file=sys.stderr)
            return EXIT_FAIL
        surfaces = {
            k: {"entrypoint": v.get("entrypoint"), "exists": (repo_root / str(v.get("entrypoint", ""))).exists()}
            for k, v in (manifest.get("surfaces") or {}).items()
        }
        print(json.dumps({"version": manifest.get("version"), "surfaces": surfaces}, indent=2))
        return EXIT_PASS

    if not args.skip_manifest_gate:
        report = verify_trusted_manifest(repo_root)
        if not report["ok"]:
            fc = int(report.get("finding_count", 0))
            print(f'{{"status": "FAIL", "gate": "trusted_manifest", "finding_count": {fc}}}', file=sys.stderr)
            return EXIT_FAIL

    extra = list(getattr(args, "extra_args", []) or [])
    if extra and extra[0] == "--":
        extra = extra[1:]

    if args.command == "ide":
        try:
            cmd = _build_ide_command(extra)
        except ValueError as exc:
            print(json.dumps({"status": "FAIL", "reason": str(exc)}), file=sys.stderr)
            return EXIT_FAIL
    elif args.command == "streamlit" and getattr(args, "explorer", False):
        cmd = [sys.executable, "-m", "streamlit", "run", "adam-os/streamlit/cartridge_explorer.py", *extra]
    else:
        cmd = [*SURFACE_DISPATCH[args.command], *extra]

    if args.dry_run:
        print(json.dumps({"dry_run": True, "command": cmd, "cwd": str(repo_root)}))
        return EXIT_PASS

    completed = subprocess.run(cmd, cwd=str(repo_root), check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
