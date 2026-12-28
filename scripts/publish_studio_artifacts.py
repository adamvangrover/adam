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

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adam.core.verify import load_manifest, manifest_findings  # noqa: E402

OUT = ROOT / "apps" / "studio" / "src" / "artifacts"
KIT = "reports/market_mayhem/2026-11-25"
EVIDENCE = f"{KIT}/market_mayhem_2026_11_25.prov.json"
PDIL_RULES = f"{KIT}/pdil_v30_next.json"
EXPERIENCE = "EXPERIENCE.md"
CONTROL_PLANE_POLICY = "lab/control_plane/policy.yaml"
MARKET_HARNESS = "lab/harness/market_intelligence.py"
LAB_PROMPTS = "prompt_library/lab_routing_kernel_prompts.yaml"
TRUSTED_MANIFEST = "config/trusted_manifest.json"
MESSAGE_BOARD = "data/message_board/board.jsonl"
MARKET_SNAPSHOT = "data/snapshots/market_snapshot_v1.jsonl"
VOLATILE = ("prov:endedAtTime",)
RULE_HEADING_RE = re.compile(r"^###\s+`([^`]+)`\s+[—-]\s+(.+)$")
RULE_LAYER_RE = re.compile(r"^-\s+\*\*Layer:\*\*\s+(.+)$")
PROV_CONTEXT = {
    "prov": "http://www.w3.org/ns/prov#",
    "adam": "https://github.com/adamvangrover/adam/ns#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "prov:endedAtTime": {"@type": "xsd:dateTime"},
}
MANIFEST_SIGNATURE = (
    "gh attestation verify config/trusted_manifest.json --repo adamvangrover/adam "
    "--signer-workflow adamvangrover/adam/.github/workflows/trusted-manifest-attest.yml --source-ref refs/heads/main"
)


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


def _sha256_file(rel_path: str) -> str:
    return "sha256:" + hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()


def _allowed_actions(layer0_status: str) -> list[str]:
    if layer0_status == "FAIL":
        return ["REJECT", "REQUEST_REPAIR"]
    return ["APPROVE", "REJECT", "EDIT_WITH_REASON", "REQUEST_REPAIR", "PROMOTE_RULE"]


def _control_plane_queue() -> dict:
    policy_path = ROOT / CONTROL_PLANE_POLICY
    policy = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
    policy_sha = _sha256_file(CONTROL_PLANE_POLICY)
    tiers = policy.get("confidence_tiers", {})
    promotion = policy.get("promotion", {})
    pending: list[dict] = []

    live_dir = ROOT / "logs" / "control_plane"
    if live_dir.is_dir():
        for fp in sorted(live_dir.glob("*.json")):
            try:
                doc = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            items = doc.get("pending_approvals") if isinstance(doc, dict) else None
            if isinstance(items, list):
                pending.extend(items)

    if not pending:
        pending = [
            {
                "task_id": f"cp-policy-gate-{policy.get('policy_version', 'v31.0')}",
                "source_type": "control_plane",
                "title": f"Control Plane Promotion Gate ({policy.get('policy_version', 'adam.control.v31.0')})",
                "audit_record_id": f"control-plane:{policy.get('policy_version', 'adam.control.v31.0')}",
                "audit_record_sha256": policy_sha,
                "layer0_status": "HOLD",
                "arbitration_decision": "ESCALATE_HITL",
                "allowed_actions": _allowed_actions("HOLD"),
                "status": "PENDING",
                "summary": (
                    f"Gate1 min_quality={promotion.get('min_quality_score', 0.75)}, "
                    f"autonomous_min={tiers.get('autonomous_min', 0.85)}, "
                    f"protected_prefixes={len(policy.get('protected_prefixes', []))}."
                ),
                "metadata": {
                    "policy_version": policy.get("policy_version"),
                    "jsonlogic_version": policy.get("jsonlogic_version"),
                    "protected_prefixes": policy.get("protected_prefixes", []),
                    "gate1_floors": promotion.get("gate1_floors", {}),
                },
            }
        ]

    return {
        "schema_version": "control_plane_queue.v1",
        "source": CONTROL_PLANE_POLICY,
        "policy_version": policy.get("policy_version", "adam.control.v31.0"),
        "jsonlogic_version": policy.get("jsonlogic_version", "pdil_v30.next.2026-11-25"),
        "confidence_tiers": tiers,
        "protected_prefixes": policy.get("protected_prefixes", []),
        "pending_approvals": pending,
    }


def _challenger_verdicts(report: dict, evidence_doc: dict, evidence_sha256: str) -> dict:
    verdicts: list[dict] = []
    live_dir = ROOT / "logs" / "challenger_verdicts"
    if live_dir.is_dir():
        for fp in sorted(live_dir.glob("*.json")):
            try:
                doc = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            items = doc.get("verdicts") if isinstance(doc, dict) else None
            if isinstance(items, list):
                verdicts.extend(items)

    if not verdicts:
        issue_id = str(report.get("issue_id") or evidence_doc.get("issue_id") or "market-mayhem")
        l0 = str(report.get("layer0_status") or "HOLD")
        verdicts = [
            {
                "task_id": f"challenger-{issue_id}",
                "source_type": "challenger_verdict",
                "title": f"Blind A2A Challenger Verdict — {issue_id}",
                "audit_record_id": f"challenger:{issue_id}",
                "audit_record_sha256": evidence_sha256,
                "layer0_status": l0,
                "arbitration_decision": "HARD_ABORT" if l0 == "FAIL" else "ESCALATE_HITL",
                "allowed_actions": _allowed_actions(l0),
                "status": "PENDING",
                "summary": "No live blind challenge recorded yet; awaiting cross-family challenge run before Tier 2 review.",
                "metadata": {
                    "verdict_source": "awaiting_live_challenge",
                    "cross_family_verified": False,
                    "cot_stripped": False,
                    "self_confidence_stripped": False,
                    "harness_module": MARKET_HARNESS,
                    "evidence_envelopes_count": len(evidence_doc.get("evidence_envelopes", [])),
                },
            }
        ]

    return {
        "schema_version": "challenger_verdicts.v1",
        "source": MARKET_HARNESS,
        "verdicts": verdicts,
    }


def _review_packets(report: dict, evidence_doc: dict, evidence_sha256: str) -> dict:
    prompts_doc = yaml.safe_load((ROOT / LAB_PROMPTS).read_text(encoding="utf-8")) or {}
    prompts_sha = _sha256_file(LAB_PROMPTS)
    template_ids = [t.get("template_id") for t in prompts_doc.get("templates", []) if isinstance(t, dict)]
    packets: list[dict] = []

    lab_runs = ROOT / "logs" / "lab_runs"
    if lab_runs.is_dir():
        for fp in sorted(lab_runs.rglob("REVIEW_PACKET.json")):
            try:
                doc = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(doc, dict):
                l0 = str(doc.get("layer0_verdict") or doc.get("layer0_status") or "HOLD").upper()
                if l0 not in ("PASS", "HOLD", "FAIL"):
                    l0 = "FAIL" if "FAIL" in l0 else "HOLD"
                packets.append(
                    {
                        "task_id": str(doc.get("run_id") or fp.parent.name),
                        "source_type": "review_packet",
                        "title": f"ReviewPacket — {doc.get('run_id', fp.parent.name)}",
                        "audit_record_id": str(doc.get("run_id") or fp.parent.name),
                        "audit_record_sha256": "sha256:" + hashlib.sha256(fp.read_bytes()).hexdigest(),
                        "layer0_status": l0,
                        "arbitration_decision": "HARD_ABORT" if l0 == "FAIL" else "ESCALATE_HITL",
                        "allowed_actions": _allowed_actions(l0),
                        "status": "PENDING",
                        "summary": str(doc.get("summary") or "Lab ReviewPacket pending Tier 2 signoff."),
                        "metadata": doc,
                    }
                )

    if not packets:
        l0 = str(report.get("layer0_status") or "HOLD")
        issue_id = str(report.get("issue_id") or evidence_doc.get("issue_id") or "acceptance-kit")
        packets = [
            {
                "task_id": f"review-packet-{issue_id}",
                "source_type": "review_packet",
                "title": f"ReviewPacket — {prompts_doc.get('suite_id', 'lab_routing_kernel_prompts')}",
                "audit_record_id": f"review-packet:{issue_id}",
                "audit_record_sha256": prompts_sha,
                "layer0_status": l0,
                "arbitration_decision": "HARD_ABORT" if l0 == "FAIL" else "ESCALATE_HITL",
                "allowed_actions": _allowed_actions(l0),
                "status": "PENDING",
                "summary": (
                    f"{len(template_ids)} lab prompt templates bound to "
                    f"{prompts_doc.get('authority_precedence_profile', 'authority_precedence')} "
                    f"(evidence {evidence_sha256[:19]}…)."
                ),
                "metadata": {
                    "suite_id": prompts_doc.get("suite_id"),
                    "path_boundary": prompts_doc.get("path_boundary"),
                    "authority_precedence_profile": prompts_doc.get("authority_precedence_profile"),
                    "template_ids": template_ids,
                },
            }
        ]

    return {
        "schema_version": "review_packets.v1",
        "source": LAB_PROMPTS,
        "packets": packets,
    }


def _adam_loop_bundle(report: dict, evidence_sha256: str) -> dict:
    manifest_sha = _sha256_file(TRUSTED_MANIFEST)
    pdil_sha = _sha256_file(PDIL_RULES)
    snapshot_sha = _sha256_file(MARKET_SNAPSHOT)
    snapshot_lines = sum(
        1 for line in (ROOT / MARKET_SNAPSHOT).read_text(encoding="utf-8").splitlines() if line.strip()
    )
    manifest_ok = not manifest_findings(load_manifest())

    capture_items = [
        {
            "artifact_id": "trusted_manifest",
            "path": TRUSTED_MANIFEST,
            "sha256": manifest_sha,
            "status": "READY" if manifest_ok else "PENDING_SEAL",
            "notes": "digests match" if manifest_ok else "digest mismatch",
        },
        {
            "artifact_id": "pdil_ruleset",
            "path": PDIL_RULES,
            "sha256": pdil_sha,
            "status": "SEALED",
            "notes": f"jsonLogic_version={report.get('jsonLogic_version', 'unknown')}",
        },
        {
            "artifact_id": "evidence_envelope",
            "path": EVIDENCE,
            "sha256": evidence_sha256,
            "status": (
                "SEALED"
                if report.get("layer0_status") == "PASS" and not report.get("integrity_findings")
                else "PENDING_SEAL"
            ),
            "notes": (
                f"layer0_status={report.get('layer0_status', 'HOLD')}, "
                f"integrity_findings={len(report.get('integrity_findings') or [])}"
            ),
        },
        {
            "artifact_id": "market_snapshot_v1",
            "path": MARKET_SNAPSHOT,
            "sha256": snapshot_sha,
            "status": "READY",
            "notes": f"{snapshot_lines} bitemporal market observations staged for Dec 31 21:05 UTC seal",
        },
        {
            "artifact_id": "control_plane_policy",
            "path": CONTROL_PLANE_POLICY,
            "sha256": _sha256_file(CONTROL_PLANE_POLICY),
            "status": "READY",
            "notes": "ADAM CONTROL v31.0 policy ruleset",
        },
    ]

    all_ready = all(item["status"] in ("SEALED", "READY") for item in capture_items)
    if not manifest_ok:
        seal_status = "MANIFEST_MISMATCH"
    elif not all_ready:
        seal_status = "PENDING_EVIDENCE_SEAL"
    else:
        seal_status = "READY_TO_SEAL"

    return {
        "schema_version": "adam_loop_bundle.v1",
        "bundle_id": "adam-loop-bundle",
        "prov_context": PROV_CONTEXT,
        "manifest_ok": manifest_ok,
        "manifest_signature": MANIFEST_SIGNATURE,
        "capture_pass1": {
            "snapshot_id": "CAPTURE_PASS1",
            "target_seal_utc": "2026-12-31T21:05:00Z",
            "seal_status": seal_status,
            "cli_handoff": MANIFEST_SIGNATURE,
            "artifacts": capture_items,
        },
    }


def _message_board() -> dict:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.adam.core.message_board import MessageBoard

    return MessageBoard.from_config(ROOT).to_studio_artifact()


def _artifacts() -> dict[str, str]:
    report = _slice_report()
    evidence_text = (ROOT / EVIDENCE).read_text(encoding="utf-8")
    evidence_doc = json.loads(evidence_text)
    evidence_sha256 = "sha256:" + hashlib.sha256(evidence_text.encode("utf-8")).hexdigest()
    index = {
        "version": "studio_artifacts.v2",
        "artifacts": [
            {"id": "slice_report", "kind": "slice_report", "path": "artifacts/slice_report.json", "source": KIT},
            {
                "id": "evidence_header",
                "kind": "evidence_header",
                "path": "artifacts/market_mayhem_2026_11_25.prov.json",
                "source": EVIDENCE,
            },
            {"id": "hitl_queue", "kind": "hitl_queue", "path": "artifacts/hitl_queue.json", "source": EXPERIENCE},
            {
                "id": "control_plane_queue",
                "kind": "control_plane_queue",
                "path": "artifacts/control_plane_queue.json",
                "source": CONTROL_PLANE_POLICY,
            },
            {
                "id": "challenger_verdicts",
                "kind": "challenger_verdicts",
                "path": "artifacts/challenger_verdicts.json",
                "source": MARKET_HARNESS,
            },
            {
                "id": "review_packets",
                "kind": "review_packets",
                "path": "artifacts/review_packets.json",
                "source": LAB_PROMPTS,
            },
            {
                "id": "adam_loop_bundle",
                "kind": "adam_loop_bundle",
                "path": "artifacts/adam_loop_bundle.json",
                "source": TRUSTED_MANIFEST,
            },
            {
                "id": "message_board",
                "kind": "message_board",
                "path": "artifacts/message_board.json",
                "source": MESSAGE_BOARD,
            },
        ],
    }
    dump = lambda obj: json.dumps(obj, indent=2, sort_keys=True) + "\n"  # noqa: E731
    return {
        "index.json": dump(index),
        "slice_report.json": dump(report),
        "market_mayhem_2026_11_25.prov.json": evidence_text,
        "hitl_queue.json": dump(_hitl_queue(report, evidence_doc, evidence_sha256)),
        "control_plane_queue.json": dump(_control_plane_queue()),
        "challenger_verdicts.json": dump(_challenger_verdicts(report, evidence_doc, evidence_sha256)),
        "review_packets.json": dump(_review_packets(report, evidence_doc, evidence_sha256)),
        "message_board.json": dump(_message_board()),
        "adam_loop_bundle.json": dump(_adam_loop_bundle(report, evidence_sha256)),
    }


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
