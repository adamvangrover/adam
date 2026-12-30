#!/usr/bin/env python3
"""Synchronize and verify canonical boot instructions, manifest, and vendor adapters.

    python3 scripts/build_instructions.py           # regenerate machine index, manifest, llms.txt, and adapter headers
    python3 scripts/build_instructions.py --verify  # fail CI on any manifest, skill-link, or vendor adapter drift
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_machine_index as bmi  # noqa: E402

START_MARKER = "<!-- adam:canonical-boot:start -->"
END_MARKER = "<!-- adam:canonical-boot:end -->"
BLOCK_RE = re.compile(rf"{re.escape(START_MARKER)}.*?{re.escape(END_MARKER)}", re.DOTALL)

VENDOR_ADAPTERS = (
    "CLAUDE.md",
    ".openai/instructions.md",
    ".meta/muse_guidelines.md",
)
CLAUDE_CONFIG = REPO_ROOT / ".claude" / "config.json"


def render_canonical_boot_block(cfg: dict) -> str:
    boot = " -> ".join(cfg["boot_chain"])
    return "\n".join([
        START_MARKER,
        f"> **Canonical Boot Chain ({cfg['version']}):** `{boot}`",
        "> **Single-Fetch Manifest (Path A only; `lab/` excluded by default):** "
        f"`adam.manifest.json` ([Pages]({bmi.PAGES_BASE}adam.manifest.json) | [llms.txt]({bmi.PAGES_BASE}llms.txt))",
        "> **Canonical MCP Server:** `adam mcp --server core` (`server/mcp_server.py`, schemas in `mcp.json`) | "
        "**Skills:** `.agents/skills/` (mirrored to `.claude/skills/`, `.devin/skills/`)",
        END_MARKER,
    ])


def _sync_adapter(path: Path, block: str) -> str:
    text = path.read_text(encoding="utf-8")
    if BLOCK_RE.search(text):
        return BLOCK_RE.sub(block, text, count=1)
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        return "\n".join([lines[0], "", block, "", *lines[1:]]) + "\n"
    return f"{block}\n\n{text}"


def build_all() -> None:
    cfg = bmi.load_config()
    bmi.INDEX.write_text(bmi.render_index(cfg), encoding="utf-8")
    bmi.LLMS.write_text(bmi.render_llms(cfg), encoding="utf-8")
    bmi.MANIFEST.write_text(bmi.render_manifest(cfg), encoding="utf-8")

    block = render_canonical_boot_block(cfg)
    for rel in VENDOR_ADAPTERS:
        target = REPO_ROOT / rel
        if target.is_file():
            target.write_text(_sync_adapter(target, block), encoding="utf-8")
    print(f"Synchronized machine index, manifest, llms.txt, and {len(VENDOR_ADAPTERS)} vendor adapters.")


def verify_instructions() -> bool:
    cfg = bmi.load_config()
    errors: list[str] = []

    for required in ("AGENTS.md", "CONSTITUTION.md", "llms.txt", "adam.manifest.json"):
        if not (REPO_ROOT / required).is_file():
            errors.append(f"required instruction file missing: {required}")

    errors.extend(bmi.verify(cfg))

    expected_block = render_canonical_boot_block(cfg)
    for rel in VENDOR_ADAPTERS:
        target = REPO_ROOT / rel
        if not target.is_file():
            errors.append(f"vendor adapter missing: {rel}")
            continue
        text = target.read_text(encoding="utf-8")
        match = BLOCK_RE.search(text)
        if not match or match.group(0) != expected_block:
            errors.append(f"vendor adapter boot block drifted: {rel} (run python3 scripts/build_instructions.py)")

    if CLAUDE_CONFIG.is_file():
        data = json.loads(CLAUDE_CONFIG.read_text(encoding="utf-8"))
        ctx = data.get("assistant_integration", {}).get("context_files", [])
        if "adam.manifest.json" not in ctx:
            errors.append(".claude/config.json missing 'adam.manifest.json' in context_files")
        if data.get("mcp", {}).get("server_entrypoint") != "server/mcp_server.py":
            errors.append(".claude/config.json mcp.server_entrypoint must point to 'server/mcp_server.py'")
    else:
        errors.append("missing .claude/config.json")

    if errors:
        for err in errors:
            print(f"FAIL {err}", file=sys.stderr)
        print(f"Instruction verification FAILED ({len(errors)} violation(s)).", file=sys.stderr)
        return False

    print("Instruction files, manifest, skill symlinks, and vendor adapters verified successfully.")
    return True


def main() -> None:
    if "--verify" in sys.argv:
        if not verify_instructions():
            sys.exit(1)
    else:
        build_all()


if __name__ == "__main__":
    main()
