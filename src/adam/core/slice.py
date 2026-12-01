"""Vertical slice: evaluate an acceptance kit through ComputeKernelPort and return the Layer 0 verdict."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from src.adam.core.verify import MANIFEST, REPO_ROOT, load_manifest, manifest_findings, pdil_findings, prov_record

EXIT_CODES = {"PASS": 0, "HOLD": 2, "FAIL": 4}
EPISTEMIC_CLASSES = {"OBSERVED", "CALCULATED", "SYNTHETIC_CALIBRATED", "STATIC_FIXTURE", "MODEL_EST", "PENDING",
                     "REJECTED"}


class KitError(RuntimeError):
    """The kit is missing or malformed (Layer 0 FAIL)."""


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise KitError(f"{path}: {exc}") from exc
    if not isinstance(value, dict):
        raise KitError(f"{path}: expected a JSON object")
    return value


def _integrity_ok(kit: Path, pdil_path: Path) -> bool:
    sums = kit / "SHA256SUMS"
    if not sums.is_file():
        return False
    expected = {name.strip(): digest for digest, _, name in
                (line.partition("  ") for line in sums.read_text(encoding="utf-8").splitlines() if line.strip())}
    return expected.get(pdil_path.name) == hashlib.sha256(pdil_path.read_bytes()).hexdigest()


def _laundering_violations(envelopes: list[Mapping[str, Any]], summary: Mapping[str, Any]) -> list[str]:
    errors = []
    counts = dict.fromkeys(EPISTEMIC_CLASSES, 0)
    for env in envelopes:
        eid, cls = env.get("envelope_id", "?"), env.get("epistemic_class")
        if cls not in EPISTEMIC_CLASSES:
            errors.append(f"{eid}: unknown epistemic_class {cls!r}")
            continue
        counts[cls] += 1
        if "claimed_epistemic_class" in env and env["claimed_epistemic_class"] != cls:
            errors.append(f"{eid}: claimed {env['claimed_epistemic_class']} but is {cls}")
        uri = env.get("canonical_uri")
        if cls == "OBSERVED" and not (isinstance(uri, str) and uri.startswith("https://")):
            errors.append(f"{eid}: OBSERVED requires an https:// canonical_uri")
    if {k: summary.get(k, 0) for k in EPISTEMIC_CLASSES} != counts:
        errors.append("epistemic_summary does not match envelopes")
    return errors


def evaluate_kit(kit: Path, kernel: Any, manifest_path: Path = MANIFEST, root: Path = REPO_ROOT) -> dict[str, Any]:
    """Return the slice report; ``report['exit_code']`` is 0/2/4. Integrity findings force FAIL (FAIL > HOLD)."""
    pdil_path = kit / "pdil_v30_next.json"
    provs = sorted(kit.glob("*.prov.json"))
    if len(provs) != 1:
        raise KitError(f"{kit}: expected exactly one *.prov.json, found {len(provs)}")
    pdil, prov = _load_json(pdil_path), _load_json(provs[0])
    envelopes = prov.get("evidence_envelopes") or []
    gate = prov.get("governance_gate") or {}
    violations = _laundering_violations(envelopes, prov.get("epistemic_summary") or {})
    manifest = load_manifest(manifest_path)
    integrity = manifest_findings(manifest, root) + pdil_findings(manifest, pdil_path)
    if not _integrity_ok(kit, pdil_path):
        integrity.append("kit SHA256SUMS does not match pdil_v30_next.json")
    lags = [e["lag_business_days"] for e in envelopes if isinstance(e.get("lag_business_days"), int)]
    unsealed = sum(1 for e in envelopes if not e.get("artifact_sha256"))
    unsealed += 0 if (prov.get("provenance") or {}).get("artifact_sha256") else 1
    inputs = {
        "epistemic_laundering_violations": len(violations),
        "pdil_version_present": bool(pdil.get("jsonLogic_version"))
        and prov.get("pdil_ruleset_version") == pdil.get("jsonLogic_version"),
        "evaluator_integrity_ok": not integrity,
        "max_series_lag_days": max(lags, default=0),
        "unsealed_hash_count": unsealed,
        "is_tier2_publication": gate.get("is_tier2_publication", True) is not False,
        "human_approval_valid": False,  # Sprint 0: no signed-approval verifier; no flag can set this
        "sentinel_veto_triggered": False,
    }
    if integrity:  # never run a rejected ruleset: FAIL with zero scores
        status, layer1, effective = "FAIL", 0.0, 0.0
    else:
        status = kernel.evaluate(pdil, "layer0_gate_status", inputs)
        if status not in EXIT_CODES:
            status = "FAIL"
        scores = gate.get("layer1_component_scores") or {}
        layer1 = kernel.evaluate(pdil, "layer1_weighted_score", {k: float(scores.get(k, 0.0)) for k in
                                                                  ("analytical_accuracy", "epistemic_governance",
                                                                   "actionability_pareto")})
        effective = kernel.evaluate(pdil, "effective_autonomous_score", {"layer0_status": status, "layer1_score": layer1})
    report = {
        "kit": str(kit),
        "issue_id": prov.get("issue_id"),
        "jsonLogic_version": pdil.get("jsonLogic_version"),
        "inputs": inputs,
        "violations": violations,
        "integrity_findings": integrity,
        "layer0_status": status,
        "layer1_score": layer1,
        "effective_autonomous_score": effective,
        "exit_code": EXIT_CODES[status],
    }
    report["prov"] = prov_record(report)
    return report
