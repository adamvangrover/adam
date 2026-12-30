"""``adam inspect`` and ``adam install`` helpers for hot-loading ADAM into agent clients."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "adam.manifest.json"
PRIMITIVE_KINDS = ("skills", "prompts", "tasks", "workflows", "evals", "benchmarks")


def load_hotload_manifest(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    path = repo_root / "adam.manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run python3 scripts/build_machine_index.py")
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_inspect(kind: str = "all", as_json: bool = False, repo_root: Path = REPO_ROOT) -> int:
    try:
        manifest = load_hotload_manifest(repo_root)
    except FileNotFoundError as exc:
        print(f"adam inspect: FAIL — {exc}", file=sys.stderr)
        return 4

    if kind == "all":
        payload: dict[str, Any] = {
            "project": manifest["project"],
            "release_version": manifest["release_version"],
            "default_scope": manifest["default_scope"],
            "include_lab": manifest["include_lab"],
            "counts": manifest["counts"],
            "mcp": manifest["mcp"],
            "urls": manifest["urls"],
        }
    else:
        payload = {"kind": kind, "count": len(manifest.get(kind, [])), "items": manifest.get(kind, [])}

    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if kind == "all":
        print(f"ADAM Hot-Load Manifest v{manifest['release_version']} (scope={manifest['default_scope']}, include_lab={manifest['include_lab']})")
        for k in PRIMITIVE_KINDS:
            print(f"  {k:12s}: {manifest['counts'].get(k, 0)}")
        print(f"  mcp server  : {manifest['mcp']['cli_command']} ({manifest['mcp']['canonical_server']})")
        print(f"  pages url   : {manifest['urls']['manifest_pages']}")
        return 0

    for item in payload["items"]:
        label = item.get("title") or item.get("description") or item.get("command") or item.get("path", "")
        print(f"{item['id']:32s} (~{item['token_estimate']:4d} tok) {label[:80]}")
    return 0


def build_client_config(target: str, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    server_script = str((repo_root / "server" / "mcp_server.py").resolve())
    command = "python3" if ".cache/uv" in sys.executable else sys.executable
    mcp_entry = {
        "command": command,
        "args": [server_script],
        "env": {"PYTHONPATH": str(repo_root.resolve())},
    }
    if target == "claude":
        return {"mcpServers": {"adam": mcp_entry}}
    if target == "codex":
        return {
            "mcp_servers": {"adam": mcp_entry},
            "skills_dir": str((repo_root / ".agents" / "skills").resolve()),
            "instructions": str((repo_root / "AGENTS.md").resolve()),
        }
    if target == "gemini":
        return {
            "mcpServers": {"adam": mcp_entry},
            "contextFileName": ["AGENTS.md", "llms.txt"],
            "skillsDir": str((repo_root / ".agents" / "skills").resolve()),
        }
    return {"mcpServers": {"adam": mcp_entry}, "manifest": str((repo_root / "adam.manifest.json").resolve())}


def cmd_install(
    target: str,
    dest: Path | None = None,
    dry_run: bool = False,
    repo_root: Path = REPO_ROOT,
) -> int:
    config = build_client_config(target, repo_root)
    target_files = {
        "claude": ".mcp.json",
        "codex": "codex.adam.json",
        "gemini": "gemini.adam.json",
        "mcp": "adam.mcp.json",
    }
    filename = target_files[target]
    rendered = json.dumps(config, indent=2) + "\n"

    if dry_run or dest is None:
        print(rendered, end="")
        return 0

    out_dir = dest.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / filename
    out_file.write_text(rendered, encoding="utf-8")
    print(f"adam install ({target}): wrote {out_file}")
    return 0
