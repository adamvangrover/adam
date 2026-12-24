#!/usr/bin/env python3
"""Publish read-only JSON artifacts for the presentation-only studio dashboard (apps/studio/src/artifacts/).

Runs ``adam slice --json`` on the acceptance kit (paths made repo-relative) and copies the kit's EvidenceEnvelope
header verbatim. The studio never runs Path A; it only renders these files. ``--check`` exits 1 on drift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "apps" / "studio" / "src" / "artifacts"
KIT = "reports/market_mayhem/2026-11-25"
EVIDENCE = f"{KIT}/market_mayhem_2026_11_25.prov.json"
EXPERIENCE = "EXPERIENCE.md"
VOLATILE = ("prov:endedAtTime",)
RULE_HEADING_RE = re.compile(r"^###\s+`([^`]+)`\s+[—-]\s+(.+)$")
RULE_LAYER_RE = re.compile(r"^-\s+\*\*Layer:\*\*\s+(.+)$")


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
    if not proc.stdout.strip() and (ROOT / ".adam_halt").exists():
        return {
            "issue_id": "HALTED",
            "kit": KIT,
            "layer0_status": "HOLD",
            "exit_code": proc.returncode,
            "error": proc.stderr.strip() or "kill latch active (.adam_halt)",
            "violations": ["kill_latch_active"],
            "integrity_findings": [],
            "published_from": {"command": f"adam slice --kit {KIT} --json", "exit_code": proc.returncode},
        }
    report = _relative(json.loads(proc.stdout))  # after parsing: CLI JSON escapes non-ASCII checkout paths
    report["published_from"] = {"command": f"adam slice --kit {KIT} --json", "exit_code": proc.returncode}
    return report


def _staged_experience_rules() -> list[dict[str, str]]:
    rules: list[dict[str, str]] = []
    in_staged = False
    current: dict[str, str] | None = None
    for line in (ROOT / EXPERIENCE).read_text(encoding="utf-8").splitlines():
        if line.startswith("## Section 2"):
            in_staged = True
            continue
        if in_staged and line.startswith("## "):
            break
        if not in_staged:
            continue
        heading = RULE_HEADING_RE.match(line.strip())
        if heading:
            current = {"rule_id": heading.group(1), "title": heading.group(2), "layer": "Unspecified"}
            rules.append(current)
            continue
        if current is not None:
            layer = RULE_LAYER_RE.match(line.strip())
            if layer:
                current["layer"] = layer.group(1)
    return rules


def _hitl_queue(report: dict, evidence_doc: dict, evidence_sha256: str) -> dict:
    gate = evidence_doc.get("governance_gate", {})
    l0 = str(report.get("layer0_status") or gate.get("layer0_status") or "HOLD")
    allowed = (
        ["REJECT", "REQUEST_REPAIR"]
        if l0 == "FAIL"
        else ["APPROVE", "REJECT", "EDIT_WITH_REASON", "REQUEST_REPAIR", "PROMOTE_RULE"]
    )
    arb = "HARD_ABORT" if l0 == "FAIL" else ("ESCALATE_HITL" if gate.get("requires_human_approval", True) else "COMMIT_AUTO")
    task_id = str(report.get("issue_id") or evidence_doc.get("issue_id") or "acceptance-kit")
    return {
        "schema_version": "operator_harness_queue.v1",
        "kill_latch_active": (ROOT / ".adam_halt").exists(),
        "pending_packets": [
            {
                "task_id": task_id,
                "audit_record_id": task_id,
                "audit_record_sha256": evidence_sha256,
                "mode": "HYBRID",
                "layer0_status": l0,
                "arbitration_decision": arb,
                "allowed_actions": allowed,
                "status": "PENDING",
            }
        ],
        "staged_experience_rules": _staged_experience_rules(),
        "recorded_decisions": [],
    }


def _artifacts() -> dict[str, str]:
    report = _slice_report()
    evidence_text = (ROOT / EVIDENCE).read_text(encoding="utf-8")
    evidence_doc = json.loads(evidence_text)
    evidence_sha256 = "sha256:" + hashlib.sha256(evidence_text.encode("utf-8")).hexdigest()
    index = {"version": "studio_artifacts.v1", "artifacts": [
        {"id": "slice_report", "kind": "slice_report", "path": "artifacts/slice_report.json", "source": KIT},
        {"id": "evidence_header", "kind": "evidence_header", "path": "artifacts/market_mayhem_2026_11_25.prov.json",
         "source": EVIDENCE},
        {"id": "hitl_queue", "kind": "hitl_queue", "path": "artifacts/hitl_queue.json", "source": EXPERIENCE}]}
    dump = lambda obj: json.dumps(obj, indent=2, sort_keys=True) + "\n"  # noqa: E731
    return {"index.json": dump(index), "slice_report.json": dump(report),
            "market_mayhem_2026_11_25.prov.json": evidence_text,
            "hitl_queue.json": dump(_hitl_queue(report, evidence_doc, evidence_sha256))}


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
