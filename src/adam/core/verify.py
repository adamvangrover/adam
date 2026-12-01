"""Trusted evaluator manifest (SHA-256 of protected assets) and W3C PROV-O verdict records.

The manifest is tool-generated (`adam verify --write-manifest`); never hand-edit it. Any missing or mismatched
protected asset, or a PDIL ruleset whose digest is not pinned, makes `evaluator_integrity_ok` false → Layer 0 FAIL.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "config" / "trusted_manifest.json"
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
UNSIGNED = {"approved_by": None, "approved_at": None, "base_ref": None,
            "note": "Reviewer sign-off: after a manual diff of protected assets against the base branch, fill in "
                    "approved_by/approved_at/base_ref (adam verify --write-manifest --approved-by ... --base-ref ...)."}
PROV_CONTEXT = {"prov": "http://www.w3.org/ns/prov#", "adam": "https://github.com/adamvangrover/adam/ns#"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest(root: Path = REPO_ROOT, approval: dict[str, Any] | None = None) -> dict[str, Any]:
    rulesets = {}
    for rel in PDIL_RULESETS:
        version = json.loads((root / rel).read_text(encoding="utf-8"))["jsonLogic_version"]
        rulesets[version] = {"path": rel, "sha256": sha256_file(root / rel)}
    return {
        "manifest_version": "adam.trusted_manifest.v1",
        "algorithm": "sha256",
        "generated_by": "adam verify --write-manifest",
        "assets": {rel: sha256_file(root / rel) for rel in PROTECTED_ASSETS},
        "pdil_rulesets": rulesets,
        "approval": {**UNSIGNED, **(approval or {})},
    }


def approval_status(manifest: dict[str, Any] | None) -> str:
    """Informational only: sign-off is a manual reviewer step; CODEOWNERS enforces review on GitHub."""
    approval = (manifest or {}).get("approval") or {}
    if not isinstance(approval, dict):
        return "MALFORMED (approval must be an object)"
    if not approval.get("approved_by"):
        return "UNSIGNED (reviewer sign-off pending)"
    if not approval.get("base_ref"):
        return f"INCOMPLETE (signed by {approval['approved_by']} without base_ref)"
    return f"signed by {approval['approved_by']} at {approval.get('approved_at')} against {approval.get('base_ref')}"


def load_manifest(path: Path = MANIFEST) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) and value.get("algorithm") == "sha256" else None


def manifest_findings(manifest: dict[str, Any] | None, root: Path = REPO_ROOT) -> list[str]:
    """Empty list = every protected asset matches; any finding means evaluator integrity is broken."""
    if manifest is None:
        return ["trusted manifest missing or unreadable"]
    assets = manifest.get("assets") or {}
    findings = [f"protected asset not pinned: {rel}" for rel in PROTECTED_ASSETS if rel not in assets]
    findings += [f"unexpected manifest asset: {rel}" for rel in sorted(set(assets) - set(PROTECTED_ASSETS))]
    for rel in PROTECTED_ASSETS:
        path = root / rel
        if rel not in assets:
            continue
        if not path.is_file():
            findings.append(f"protected asset missing: {rel}")
        elif sha256_file(path) != assets[rel]:
            findings.append(f"protected asset digest mismatch: {rel}")
    for rel in PDIL_RULESETS:
        found = pdil_findings(manifest, root / rel)
        findings += found if not found or "not pinned" in found[0] else [f"pinned PDIL ruleset digest mismatch: {rel}"]
    return findings


def pdil_findings(manifest: dict[str, Any] | None, pdil_path: Path) -> list[str]:
    """The kit's PDIL ruleset must be byte-identical to the pinned ruleset of the same version."""
    if manifest is None:
        return ["trusted manifest missing or unreadable"]
    try:
        version = json.loads(pdil_path.read_text(encoding="utf-8")).get("jsonLogic_version")
    except (OSError, ValueError):
        return [f"PDIL ruleset unreadable: {pdil_path.name}"]
    pinned = (manifest.get("pdil_rulesets") or {}).get(version)
    if not pinned:
        return [f"PDIL ruleset version not pinned: {version!r}"]
    if pinned.get("sha256") != sha256_file(pdil_path):
        return [f"PDIL ruleset digest mismatch for {version}"]
    return []


def prov_record(report: dict[str, Any]) -> dict[str, Any]:
    """W3C PROV-O (JSON-LD) record for one Layer 0 verdict."""
    return {
        "@context": PROV_CONTEXT,
        "@type": "prov:Activity",
        "prov:used": [report.get("kit"), report.get("jsonLogic_version")],
        "prov:wasAssociatedWith": "adam:verification_engine",
        "prov:endedAtTime": datetime.now(timezone.utc).isoformat(),
        "adam:issue_id": report.get("issue_id"),
        "adam:layer0_status": report.get("layer0_status"),
        "adam:exit_code": report.get("exit_code"),
        "adam:integrity_findings": report.get("integrity_findings", []),
    }
