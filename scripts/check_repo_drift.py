#!/usr/bin/env python3
"""Compare canonical repository paths and deprecated references with repo maps."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_PATHS = (
    "dropin", "workstation", "benchmarks", "rust", "evals", "logs",
    "core/zero_trust", "src/pdil", "scripts/verify_repo_health.sh",
)
DEPRECATED_PATHS = {
    "rust_ext/src/pdil_gate.rs": "rust/adam_core/src/pdil_gate.rs",
}
DOCUMENTS = ("REPO_MAP.md", "machine_index.json", "llms.txt", "AGENTS.md", "GEMINI.md")


def build_report(root: Path = REPO_ROOT) -> dict[str, Any]:
    documents = {name: (root / name).read_text(encoding="utf-8") if (root / name).is_file() else ""
                 for name in DOCUMENTS}
    try:
        machine_index = json.loads(documents["machine_index.json"])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"machine_index.json is invalid JSON: {exc}") from exc

    findings: list[dict[str, str]] = []
    checked: list[dict[str, Any]] = []
    directory_map = machine_index.get("directory_map", {})
    for path in CANONICAL_PATHS:
        exists = (root / path).exists()
        missing_docs = []
        for document, contents in documents.items():
            if document == "machine_index.json":
                found = path in contents or ("/" not in path and path in directory_map)
            else:
                found = path in contents
            if not found:
                missing_docs.append(document)
        checked.append({"path": path, "exists": exists, "missing_references": missing_docs})
        if not exists:
            findings.append({"kind": "missing_canonical_path", "path": path})
        for document in missing_docs:
            findings.append({"kind": "missing_path_reference", "path": path, "document": document})

    for old, new in DEPRECATED_PATHS.items():
        if not (root / new).is_file():
            findings.append({"kind": "missing_replacement_path", "path": new, "replaces": old})
        for document, contents in documents.items():
            if old in contents and new not in contents:
                findings.append({
                    "kind": "stale_deprecated_reference", "path": old,
                    "replacement": new, "document": document,
                })
    return {"checked_paths": checked, "findings": findings}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit the structured diff report as JSON")
    parser.add_argument("--strict", action="store_true", help="exit 1 when any drift finding exists")
    args = parser.parse_args(argv)
    try:
        report = build_report()
    except (OSError, RuntimeError) as exc:
        print(f"drift scan error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for item in report["findings"]:
            suffix = f" ({item.get('document')})" if item.get("document") else ""
            print(f"{item['kind']}: {item['path']}{suffix}")
        print(f"Checked {len(report['checked_paths'])} canonical paths; {len(report['findings'])} drift finding(s).")
    return int(args.strict and bool(report["findings"]))


if __name__ == "__main__":
    raise SystemExit(main())
