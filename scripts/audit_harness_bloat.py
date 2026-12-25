#!/usr/bin/env python3
"""Deterministic bloat and subtraction audit for ADAM (read-only; never deletes files).

Reports:
- 0-byte non-``__init__.py`` Python stubs,
- Python files exceeding the 350-line hygiene limit (``CLAUDE.md`` §5) under active roots,
- Oversized prompt/rule markdown files (> 8 KB) burning LLM context budget.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SKIP_PARTS = frozenset({
    ".git", ".venv", "node_modules", "archive", "__pycache__", "dist", "build", ".pytest_cache",
})
ACTIVE_CODE_ROOTS = ("src", "lab", "evals", "scripts", "core")
PROMPT_ROOTS = ("prompts", "prompt_library", "rules")


def _skip(path: Path) -> bool:
    return bool(SKIP_PARTS & set(path.parts))


def audit_repo(
    root: Path,
    max_py_lines: int = 350,
    max_prompt_bytes: int = 8192,
) -> dict[str, Any]:
    empty_stubs: list[str] = []
    oversized_py: list[dict[str, Any]] = []
    oversized_prompts: list[dict[str, Any]] = []

    for sub in ACTIVE_CODE_ROOTS:
        base = root / sub
        if not base.exists():
            continue
        for py in base.rglob("*.py"):
            if _skip(py.relative_to(root)):
                continue
            rel = py.relative_to(root).as_posix()
            size = py.stat().st_size
            if size == 0 and py.name != "__init__.py":
                empty_stubs.append(rel)
                continue
            lines = sum(1 for _ in py.open("rb"))
            if lines > max_py_lines:
                oversized_py.append({"path": rel, "lines": lines})

    for sub in PROMPT_ROOTS:
        base = root / sub
        if not base.exists():
            continue
        for md in base.rglob("*.md"):
            if _skip(md.relative_to(root)):
                continue
            size = md.stat().st_size
            if size > max_prompt_bytes:
                oversized_prompts.append({
                    "path": md.relative_to(root).as_posix(),
                    "bytes": size,
                })

    oversized_py.sort(key=lambda x: x["lines"], reverse=True)
    oversized_prompts.sort(key=lambda x: x["bytes"], reverse=True)
    return {
        "empty_stubs_count": len(empty_stubs),
        "empty_stubs": sorted(empty_stubs),
        "oversized_py_count": len(oversized_py),
        "oversized_py_top": oversized_py[:15],
        "oversized_prompts_count": len(oversized_prompts),
        "oversized_prompts_top": oversized_prompts[:15],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only ADAM harness bloat audit")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--max-py-lines", type=int, default=350)
    parser.add_argument("--max-prompt-bytes", type=int, default=8192)
    args = parser.parse_args(argv)
    print(json.dumps(audit_repo(args.root, args.max_py_lines, args.max_prompt_bytes), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
