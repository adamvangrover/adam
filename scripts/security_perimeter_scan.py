#!/usr/bin/env python3
"""Inventory risky MCP package specs and PQC-deprecated algorithms in active code."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_SUFFIXES = {".py", ".rs", ".js", ".jsx", ".ts", ".tsx", ".json", ".jsonc", ".yaml", ".yml", ".toml", ".sh"}
EXCLUDED_PARTS = {"archive", "research", "lab", "tests", "node_modules", ".git"}
PQC_ALGORITHMS = (
    "Ed25519", "X25519", "secp256r1", "prime256v1", "P-256", "SECP256R1",
    "SECP256K1", "DSA", "bls12", "bn254", "ECDSA", "ES256",
)
PQC_PATTERNS = [(name, re.compile(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", re.I))
                for name in PQC_ALGORITHMS]
IRONWALLET = re.compile(r"@ironwallet/mcp-server(?:@(?P<version>[^\s\"'`,}]+))?", re.I)
NPX = re.compile(r"\bnpx\s+(?:-y|--yes)\s+(?:--package\s+)?([^\s\"'`,}]+)", re.I)
LATEST = re.compile(r"(?P<package>(?:@[A-Za-z0-9._-]+/)?[A-Za-z0-9._-]+)@latest\b", re.I)
SEMVER = re.compile(r"^v?\d+\.\d+(?:\.\d+)?(?:[-+][0-9A-Za-z.-]+)?$")
HOME_IDE_FILES = (
    ".claude.json", ".claude/settings.json", ".cursor/mcp.json",
    ".codex/config.toml", ".grok/mcp.json",
)


def _tracked_files(root: Path) -> list[Path]:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            check=True, capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return [path for path in root.rglob("*") if path.is_file() and not path.is_symlink()]
    return [root / item.decode("utf-8", errors="surrogateescape")
            for item in result.stdout.split(b"\0") if item]


def _active_code(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    return (path.suffix.lower() in CODE_SUFFIXES
            and not EXCLUDED_PARTS.intersection(rel.parts)
            and rel.as_posix() != "scripts/security_perimeter_scan.py")


def _config_files(root: Path, include_home_ide: bool) -> list[tuple[Path, Path]]:
    targets = [root / "mcp.json"] + [root / name for name in
               ("adam-os/mcp", ".claude", ".devin", ".openai", ".agents")]
    files: set[Path] = set()
    for target in targets:
        if target.is_file() and not target.is_symlink():
            files.add(target)
        elif target.is_dir() and not target.is_symlink():
            files.update(p for p in target.rglob("*") if p.is_file() and not p.is_symlink())
    found = [(path, path.relative_to(root)) for path in sorted(files)]
    if include_home_ide:
        home = Path.home()
        found.extend((home / rel, Path("~") / rel) for rel in HOME_IDE_FILES if (home / rel).is_file())
    return found


def scan(root: Path = REPO_ROOT, *, include_home_ide: bool = False) -> dict[str, list[dict[str, Any]]]:
    mcp_findings: list[dict[str, Any]] = []
    for path, display_path in _config_files(root, include_home_ide):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            raise RuntimeError(f"cannot read MCP config {display_path}: {exc}") from exc
        for line_number, line in enumerate(lines, 1):
            for match in IRONWALLET.finditer(line):
                version = match.group("version")
                if version is None or version.lower() in {"latest", "1.3.1", "1.3.2"}:
                    mcp_findings.append({
                        "path": display_path.as_posix(), "line": line_number,
                        "package": "@ironwallet/mcp-server", "version": version or "unpinned",
                        "reason": "known vulnerable release or unpinned package spec",
                    })
            latest_specs = set()
            for latest in LATEST.finditer(line):
                package = latest.group("package")
                if package.lower() == "@ironwallet/mcp-server":
                    continue
                latest_specs.add(f"{package}@latest".lower())
                mcp_findings.append({
                    "path": display_path.as_posix(), "line": line_number,
                    "package": package, "version": "latest",
                    "reason": "package spec uses the mutable @latest tag",
                })
            command = NPX.search(line)
            if command:
                spec = command.group(1).rstrip(";,")
                if spec.lower().startswith("@ironwallet/mcp-server") or spec.lower() in latest_specs:
                    continue
                version = spec.rsplit("@", 1)[-1] if "@" in spec.rsplit("/", 1)[-1] else ""
                if version.lower() == "latest" or not SEMVER.fullmatch(version):
                    mcp_findings.append({
                        "path": display_path.as_posix(), "line": line_number,
                        "package": spec, "version": version or "unpinned",
                        "reason": "npx -y package spec is not pinned to a semantic version",
                    })

    pqc_findings: list[dict[str, Any]] = []
    for path in _tracked_files(root):
        if not path.is_file() or path.is_symlink() or not _active_code(path, root):
            continue
        try:
            if path.stat().st_size > 2_000_000:
                continue
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            raise RuntimeError(f"cannot read source file {path.relative_to(root)}: {exc}") from exc
        for line_number, line in enumerate(lines, 1):
            for algorithm, pattern in PQC_PATTERNS:
                for _ in pattern.finditer(line):
                    pqc_findings.append({
                        "path": path.relative_to(root).as_posix(), "line": line_number,
                        "algorithm": algorithm, "snippet": line.strip()[:240],
                    })
    return {"mcp_findings": mcp_findings, "pqc_findings": pqc_findings}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-home-ide", action="store_true", help="also scan supported user-level IDE configs")
    parser.add_argument("--json", action="store_true", help="emit the structured report as JSON")
    parser.add_argument("--fail-on-mcp", action="store_true", help="exit 1 when MCP package findings exist")
    parser.add_argument("--fail-on-pqc", action="store_true", help="exit 1 when PQC inventory findings exist")
    args = parser.parse_args(argv)
    try:
        report = scan(include_home_ide=args.include_home_ide)
    except RuntimeError as exc:
        print(f"scan error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"MCP findings: {len(report['mcp_findings'])}")
        print(f"PQC findings: {len(report['pqc_findings'])}")
        for item in report["mcp_findings"]:
            print(f"{item['path']}:{item['line']}: {item['reason']} ({item['package']}@{item['version']})")
    return int((args.fail_on_mcp and bool(report["mcp_findings"]))
               or (args.fail_on_pqc and bool(report["pqc_findings"])))


if __name__ == "__main__":
    raise SystemExit(main())
