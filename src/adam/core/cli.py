"""``adam`` CLI. Every command checks the kill latch first. Exit codes: 0 PASS, 2 HOLD, 4 FAIL."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.adam.core.adapters.local import FileHaltLatch
from src.adam.core.adapters.registry import REPO_ROOT, AdapterConfigError, load_adapters
from src.adam.core.hotload import PRIMITIVE_KINDS, cmd_inspect, cmd_install
from src.adam.core.slice import KitError, evaluate_kit
from src.adam.core.verify import MANIFEST, build_manifest, load_manifest, manifest_findings

HOLD, FAIL = 2, 4
DEFAULT_KIT = REPO_ROOT / "reports" / "market_mayhem" / "2026-11-25"
UMBRELLA_MANIFEST = REPO_ROOT / "adam-os" / "manifest.yaml"

STREAMLIT_APPS = {
    "explorer": REPO_ROOT / "adam-os" / "streamlit" / "cartridge_explorer.py",
    "valuation": REPO_ROOT / "app.py",
    "frontend": REPO_ROOT / "frontend" / "streamlit_app.py",
}

MCP_SERVERS = {
    "core": REPO_ROOT / "server" / "mcp_server.py",
    "cartridge": REPO_ROOT / "adam-os" / "mcp" / "cartridge_tools.py",
    "legacy": REPO_ROOT / "server" / "server.py",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="adam", description="ADAM v30.next unified control plane CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sl = sub.add_parser("slice", help="halt latch -> adapters -> PDIL gate -> exit code")
    sl.add_argument("--kit", type=Path, default=DEFAULT_KIT, help="acceptance kit directory")
    sl.add_argument("--profile", default="core", help="adapter profile from config/adapters.yaml")
    sl.add_argument("--json", action="store_true", help="print the machine-readable report")

    ve = sub.add_parser("verify", help="check protected evaluator assets against config/trusted_manifest.json")
    ve.add_argument("--write-manifest", action="store_true", help="regenerate the manifest (reviewed change only)")

    sub.add_parser("halt-status", help="report the kill latch state (exit 2 when set)")

    sv = sub.add_parser("serve", help="start Flask web API (services/webapp/api.py)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=5001)

    mc = sub.add_parser("mcp", help="start an ADAM MCP server (core|cartridge|legacy)")
    mc.add_argument("--server", choices=sorted(MCP_SERVERS), default="core")
    mc.add_argument("--list-tools", action="store_true", help="print MCP tools/list JSON and exit")

    ide = sub.add_parser("ide", help="start Jules Web IDE (src/jules/ide/server.py)")
    ide.add_argument("--host", default="127.0.0.1")
    ide.add_argument("--port", type=int, default=8080)
    ide.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")

    st = sub.add_parser("streamlit", help="launch a bundled Streamlit app")
    st.add_argument("--app", choices=sorted(STREAMLIT_APPS), default="explorer")
    st.add_argument("--port", type=int, default=8501)

    ev = sub.add_parser("eval", help="run accuracy evals and/or Stage-B benchmark runner")
    ev.add_argument("--benchmark", action="store_true", help="also run evals/runner/run_benchmark.py --smoke")

    ha = sub.add_parser("harness", help="run YAML training/red-team harness suite (adam-os/harness/harness.py)")
    ha.add_argument("--suite", default="smoke", help="suite name under adam-os/harness/suites/")
    ha.add_argument("--list-suites", action="store_true", help="list available suites")

    bm = sub.add_parser("benchmark", help="run deterministic trading & market-making benchmark suite")
    bm.add_argument("--smoke", action="store_true", help="fast deterministic smoke run")
    bm.add_argument("--out", type=Path, help="output directory for JSON/PROV-O benchmark report")

    mr = sub.add_parser("mine-reports", help="mine scrubbed reports into prompt/eval/training JSONL datasets")
    mr.add_argument("--out", type=Path, help="output directory for mined datasets")

    bs = sub.add_parser("build-site", help="assemble GitHub Pages _site/ (scripts/build_pages_site.py)")
    bs.add_argument("--out", type=Path, default=REPO_ROOT / "_site")
    bs.add_argument("--skip-npm", action="store_true")
    bs.add_argument("--deterministic", action="store_true")
    bs.add_argument("--verify-hash", action="store_true")

    bu = sub.add_parser("bundle", help="build self-contained ADAM bundle (scripts/build_adam.py)")
    bu.add_argument("--profile", default="frontend-os", choices=["lite", "standard", "full", "frontend-os"])
    bu.add_argument("--out", type=Path, help="destination directory for bundle")

    ls_p = sub.add_parser("list", help="list bundled surfaces from adam-os/manifest.yaml")
    ls_p.add_argument("--json", action="store_true", help="emit raw manifest JSON")

    doc = sub.add_parser("doctor", help="check kill latch, trusted manifest, surface entry points, and toolchains")
    doc.add_argument("--json", action="store_true", help="emit machine-readable diagnostics")

    ins = sub.add_parser("inspect", help="inspect Path-A capabilities from adam.manifest.json")
    ins.add_argument("--kind", choices=["all", *PRIMITIVE_KINDS], default="all")
    ins.add_argument("--json", action="store_true", help="emit raw JSON slice")

    inst = sub.add_parser("install", help="emit or write MCP + skill client config (claude|codex|gemini|mcp)")
    inst.add_argument("--target", choices=["claude", "codex", "gemini", "mcp"], required=True)
    inst.add_argument("--dest", type=Path, help="directory to write client config (prints to stdout when omitted)")
    inst.add_argument("--dry-run", action="store_true", help="print generated config without writing files")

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


def _verify(write: bool) -> int:
    if write:
        MANIFEST.write_text(json.dumps(build_manifest(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"adam verify: wrote {MANIFEST.relative_to(REPO_ROOT)}")
    findings = manifest_findings(load_manifest())
    for finding in findings:
        print(f"  integrity: {finding}")
    print(f"adam verify: {'FAIL' if findings else 'PASS'} (evaluator_integrity_ok={not findings})")
    return FAIL if findings else 0


def _run_subprocess(cmd: list[str], extra_env: dict[str, str] | None = None) -> int:
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(REPO_ROOT))
    if extra_env:
        env.update(extra_env)
    return subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False).returncode


def _load_umbrella_manifest() -> dict:
    if not UMBRELLA_MANIFEST.is_file():
        return {"surfaces": []}
    return yaml.safe_load(UMBRELLA_MANIFEST.read_text(encoding="utf-8")) or {"surfaces": []}


def _iter_surfaces(data: dict) -> list[dict]:
    raw = data.get("surfaces", [])
    if isinstance(raw, dict):
        out = []
        for name, meta in raw.items():
            if isinstance(meta, dict):
                out.append({
                    "name": name,
                    "type": meta.get("type", name),
                    "entry_point": meta.get("entrypoint") or meta.get("entry_point") or "",
                    "run_cmd": meta.get("cli_command") or meta.get("run_cmd") or meta.get("health_check") or "",
                })
        return out
    return list(raw)


def _cmd_list(as_json: bool) -> int:
    data = _load_umbrella_manifest()
    if as_json:
        print(json.dumps(data, indent=2, sort_keys=True))
        return 0
    for s in _iter_surfaces(data):
        print(f"{s['name']:30s} [{s['type']:10s}] {s['run_cmd']}")
    return 0


def _cmd_doctor(as_json: bool) -> int:
    manifest = load_manifest()
    integrity_findings = manifest_findings(manifest)
    umbrella = _load_umbrella_manifest()
    surfaces = _iter_surfaces(umbrella)
    missing_entries = [
        s["entry_point"]
        for s in surfaces
        if s["entry_point"] and not (REPO_ROOT / s["entry_point"]).exists()
    ]
    tools = {name: shutil.which(name) for name in ("uv", "python3", "node", "cargo", "docker", "streamlit")}
    if not tools["node"]:
        nvm = sorted((Path.home() / ".nvm" / "versions" / "node").glob("*/bin/node"), reverse=True)
        if nvm:
            tools["node"] = str(nvm[0])
    ok = not integrity_findings and not missing_entries
    report = {
        "status": "PASS" if ok else "FAIL",
        "kill_latch": "clear",
        "trusted_manifest_ok": not integrity_findings,
        "trusted_manifest_findings": integrity_findings,
        "registered_surfaces": len(surfaces),
        "missing_surface_entries": missing_entries,
        "toolchains": {k: bool(v) for k, v in tools.items()},
    }
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        status_label = "PASS" if ok else "FAIL"
        manifest_label = "ok" if not integrity_findings else "failed"
        print(f"adam doctor: {status_label} ({len(surfaces)} surfaces)")
        print(f"  trusted_manifest   : {manifest_label}")
        print(f"  missing_entries    : {len(missing_entries)}")
        for k, v in tools.items():
            print(f"  tool.{k:10s}   : {'ok' if v else 'missing'}")
    return 0 if ok else FAIL


def _dispatch_surface(args: argparse.Namespace) -> int:
    py = sys.executable
    if args.command == "serve":
        return _run_subprocess(
            [py, str(REPO_ROOT / "services" / "webapp" / "api.py")],
            extra_env={"FLASK_RUN_HOST": args.host, "FLASK_RUN_PORT": str(args.port)},
        )
    if args.command == "mcp":
        target = MCP_SERVERS[args.server]
        cmd = [py, str(target)]
        if args.list_tools and args.server in ("core", "cartridge"):
            cmd.append("--list-tools")
        return _run_subprocess(cmd)
    if args.command == "ide":
        from src.jules.ide.server import run_server

        loopback_hosts = frozenset({"127.0.0.1", "localhost", "::1"})
        if args.host not in loopback_hosts:
            print(
                f"ERROR: Refusing to bind unauthenticated Jules IDE server to non-loopback host: {args.host}",
                file=sys.stderr,
            )
            return FAIL
        url = f"http://{args.host}:{args.port}/"
        if not args.no_browser:
            webbrowser.open(url)
        run_server(host=args.host, port=args.port)
        return 0
    if args.command == "streamlit":
        st_bin = shutil.which("streamlit")
        target = str(STREAMLIT_APPS[args.app])
        cmd = [st_bin, "run", target, "--server.port", str(args.port)] if st_bin else [py, "-m", "streamlit", "run", target, "--server.port", str(args.port)]
        return _run_subprocess(cmd)
    if args.command == "eval":
        rc = _run_subprocess([py, str(REPO_ROOT / "tests" / "evals" / "run_accuracy.py")])
        if rc == 0 and args.benchmark:
            rc = _run_subprocess([py, str(REPO_ROOT / "adam-os" / "harness" / "trading_benchmark.py"), "--smoke"])
        return rc
    if args.command == "harness":
        cmd = [py, str(REPO_ROOT / "adam-os" / "harness" / "harness.py")]
        cmd.extend(["--list-suites"] if args.list_suites else ["--suite", args.suite])
        return _run_subprocess(cmd)
    if args.command == "benchmark":
        cmd = [py, str(REPO_ROOT / "adam-os" / "harness" / "trading_benchmark.py")]
        if args.smoke:
            cmd.append("--smoke")
        if args.out:
            cmd.extend(["--out", str(args.out)])
        return _run_subprocess(cmd)
    if args.command == "mine-reports":
        cmd = [py, str(REPO_ROOT / "adam-os" / "harness" / "corpus_miner.py")]
        if args.out:
            cmd.extend(["--out", str(args.out)])
        return _run_subprocess(cmd)
    if args.command == "build-site":
        cmd = [py, str(REPO_ROOT / "scripts" / "build_pages_site.py"), "--out", str(args.out)]
        if args.skip_npm:
            cmd.append("--skip-npm")
        if args.deterministic:
            cmd.append("--deterministic")
        if args.verify_hash:
            cmd.append("--verify-hash")
        return _run_subprocess(cmd)
    if args.command == "bundle":
        cmd = [py, str(REPO_ROOT / "scripts" / "build_adam.py"), "--profile", args.profile]
        if args.out:
            cmd.extend(["--out", str(args.out)])
        return _run_subprocess(cmd)
    return FAIL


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
        return _verify(args.write_manifest)
    if args.command == "list":
        return _cmd_list(args.json)
    if args.command == "doctor":
        return _cmd_doctor(args.json)
    if args.command == "inspect":
        return cmd_inspect(kind=args.kind, as_json=args.json)
    if args.command == "install":
        return cmd_install(target=args.target, dest=args.dest, dry_run=args.dry_run)
    if args.command != "slice":
        return _dispatch_surface(args)
    try:
        adapters = load_adapters(args.profile)
        report = evaluate_kit(args.kit.resolve(), adapters["ComputeKernelPort"])
        adapters["AuditSinkPort"].append(
            {
                "event": "adam.slice",
                "at": datetime.now(timezone.utc).isoformat(),
                "issue_id": report["issue_id"],
                "layer0_status": report["layer0_status"],
                "jsonLogic_version": report["jsonLogic_version"],
            }
        )
    except (AdapterConfigError, KitError, KeyError, ValueError, OSError) as exc:
        report = {"layer0_status": "FAIL", "exit_code": FAIL, "error": f"{type(exc).__name__}: {exc}"}
    _print(report, args.json)
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
