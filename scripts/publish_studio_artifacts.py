#!/usr/bin/env python3
"""Publish read-only JSON artifacts for the presentation-only studio dashboard (apps/studio/src/artifacts/).

Runs ``adam slice --json`` on the acceptance kit (paths made repo-relative) and copies the kit's EvidenceEnvelope
header verbatim. The studio never runs Path A; it only renders these files. ``--check`` exits 1 on drift.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "apps" / "studio" / "src" / "artifacts"
KIT = "reports/market_mayhem/2026-11-25"
EVIDENCE = f"{KIT}/market_mayhem_2026_11_25.prov.json"
VOLATILE = ("prov:endedAtTime",)


def _relative(value: object) -> object:
    if isinstance(value, str):
        return value.replace(f"{ROOT}/", "").replace(str(ROOT), ".")
    if isinstance(value, dict):
        return {k: _relative(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_relative(v) for v in value]
    return value


def _slice_report() -> dict:
    proc = subprocess.run([sys.executable, "-m", "src.adam.core.cli", "slice", "--kit", KIT, "--json"], cwd=ROOT,
                          capture_output=True, text=True, check=False)
    report = _relative(json.loads(proc.stdout))  # after parsing: CLI JSON escapes non-ASCII checkout paths
    report["published_from"] = {"command": f"adam slice --kit {KIT} --json", "exit_code": proc.returncode}
    return report


def _artifacts() -> dict[str, str]:
    index = {"version": "studio_artifacts.v1", "artifacts": [
        {"id": "slice_report", "kind": "slice_report", "path": "artifacts/slice_report.json", "source": KIT},
        {"id": "evidence_header", "kind": "evidence_header", "path": "artifacts/market_mayhem_2026_11_25.prov.json",
         "source": EVIDENCE}]}
    dump = lambda obj: json.dumps(obj, indent=2, sort_keys=True) + "\n"  # noqa: E731
    return {"index.json": dump(index), "slice_report.json": dump(_slice_report()),
            "market_mayhem_2026_11_25.prov.json": (ROOT / EVIDENCE).read_text(encoding="utf-8")}


def _stable(name: str, text: str) -> object:
    obj = json.loads(text)
    if name == "slice_report.json":
        for key in VOLATILE:
            obj.get("prov", {}).pop(key, None)
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if published artifacts are stale")
    args = parser.parse_args(argv)
    drift = []
    for name, text in _artifacts().items():
        path = OUT / name
        if args.check:
            if not path.is_file() or _stable(name, path.read_text(encoding="utf-8")) != _stable(name, text):
                drift.append(name)
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    for name in drift:
        print(f"publish_studio_artifacts: stale {OUT.relative_to(ROOT) / name}; rerun without --check")
    return 1 if drift else 0


if __name__ == "__main__":
    sys.exit(main())
