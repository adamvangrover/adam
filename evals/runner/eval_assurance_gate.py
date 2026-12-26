"""Fail-closed Layer 0 / Layer 1 assurance gate for Market Mayhem dispatches and evidence seals.

Reuses ``sha256_file``, ``ManifestError``, and ``EXIT_HARD_ABORT`` from ``evals.runner.run_benchmark``
and ``Layer0Result`` from ``evals.runner.scorer`` when available, with stdlib fallbacks so CI jobs
running bare Python 3.12 can execute the gate without third-party wheels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from evals.runner.manifest_crypto import (
    DEFAULT_PUBKEY,
    DEFAULT_RULESET_VERSION,
    DEFAULT_SCHEMA_VERSION,
    ManifestSignatureError,
    canonicalize_manifest_bytes,
    compute_manifest_binding_digest,
    load_private_key_material,
    sign_digest_ed25519,
    sign_manifest_file,
    verify_ed25519_signature,
    verify_sigstore_bundle,
    verify_tier2_approval_block,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUBRIC = "config/assurance_rubric.json"
DEFAULT_LEDGER = "logs/decision_assurance_ledger.json"
SIMULATED_TAG = "[Simulated"
ACTIVE_CATALYST_STATES = frozenset({"SCHEDULED", "WATCH"})
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

try:
    from evals.runner.run_benchmark import EXIT_HARD_ABORT, ManifestError, sha256_file
    from evals.runner.scorer import Layer0Result
except ImportError:  # pragma: no cover - bare-Python CI fallback
    EXIT_HARD_ABORT = 4

    class ManifestError(RuntimeError):  # type: ignore[no-redef]
        """Manifest integrity failure."""

    def sha256_file(path: Path) -> str:  # type: ignore[misc]
        return hashlib.sha256(path.read_bytes()).hexdigest()

    Layer0Result = None  # type: ignore[assignment,misc]


class AssuranceGateError(RuntimeError):
    """Fail-closed Layer 0 or Layer 1 assurance gate violation (hard abort, exit 4)."""


def _resolve_path(path: str | Path, root: Path = REPO_ROOT) -> Path:
    candidate = Path(path)
    resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise AssuranceGateError(f"path escapes repository root: {path}")
    return resolved


def load_rubric(path: str | Path = DEFAULT_RUBRIC, root: Path = REPO_ROOT) -> Dict[str, Any]:
    try:
        rubric = json.loads(_resolve_path(path, root).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AssuranceGateError(f"L2-RUBRIC-06: unreadable rubric {path}: {exc}") from exc
    scale, weights = rubric.get("scale", {}), rubric.get("weights", {})
    if scale.get("min") != 1.0 or scale.get("max") != 5.0:
        raise AssuranceGateError("L2-RUBRIC-06: rubric scale must be locked to 1.0-5.0")
    required = ("grounding", "reasoning", "learning_reusability")
    if any(k not in weights for k in required):
        raise AssuranceGateError(f"L2-RUBRIC-06: rubric weights missing keys from {required}")
    total = round(sum(float(weights[k]) for k in required), 6)
    if abs(total - 1.0) > 1e-6:
        raise AssuranceGateError(f"L2-RUBRIC-06: rubric weights must sum to 1.0 (got {total})")
    return rubric


def compute_layer1_score(
    grounding: float,
    reasoning: float,
    learning_reusability: float,
    rubric: Optional[Dict[str, Any]] = None,
) -> float:
    """Compute canonical Layer 1 weighted score on the 1.0-5.0 scale."""
    rubric = rubric or load_rubric()
    lo, hi = float(rubric["scale"]["min"]), float(rubric["scale"]["max"])
    dims = {"grounding": grounding, "reasoning": reasoning, "learning_reusability": learning_reusability}
    for name, value in dims.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AssuranceGateError(f"L2-RUBRIC-06: {name} must be numeric")
        if not (lo <= float(value) <= hi):
            raise AssuranceGateError(f"L2-RUBRIC-06: {name}={value} outside canonical scale [{lo}, {hi}]")
    w = rubric["weights"]
    weighted = (
        float(w["grounding"]) * float(grounding)
        + float(w["reasoning"]) * float(reasoning)
        + float(w["learning_reusability"]) * float(learning_reusability)
    )
    return round(weighted, int(rubric.get("rounding_decimals", 2)))


def sign_manifest_payload(
    manifest_path: str | Path,
    private_key_pem: bytes | str,
    *,
    schema_version: str = DEFAULT_SCHEMA_VERSION,
    ruleset_version: str = DEFAULT_RULESET_VERSION,
    sig_path: Optional[str | Path] = None,
    root: Path = REPO_ROOT,
) -> Tuple[Path, str, str]:
    """Sign ``sha256(canonical_manifest || schema_version || ruleset_version)`` -> ``manifest.sha256.sig``."""
    manifest_resolved = _resolve_path(manifest_path, root)
    if not manifest_resolved.is_file():
        raise AssuranceGateError(f"L0-SIG-07: manifest missing for signing: {manifest_path}")
    sig_resolved = _resolve_path(sig_path, root) if sig_path is not None else None
    try:
        return sign_manifest_file(
            manifest_resolved,
            private_key_pem,
            schema_version=schema_version,
            ruleset_version=ruleset_version,
            sig_resolved=sig_resolved,
        )
    except ManifestSignatureError as exc:
        raise AssuranceGateError(str(exc)) from exc


def verify_manifest_signature(
    manifest_path: str | Path,
    *,
    sig_path: Optional[str | Path] = None,
    pubkey_path: str | Path = DEFAULT_PUBKEY,
    schema_version: str = DEFAULT_SCHEMA_VERSION,
    ruleset_version: str = DEFAULT_RULESET_VERSION,
    sigstore: bool = False,
    sigstore_identity: Optional[str] = None,
    sigstore_issuer: Optional[str] = None,
    root: Path = REPO_ROOT,
) -> str:
    """L0-SIG-07: Verify Ed25519 (or optional Sigstore) signature over bound manifest digest.

    Bound payload: ``sha256(canonical_manifest || schema_version || ruleset_version)``.
    Fails closed (``AssuranceGateError``, exit 4). Runs BEFORE ``verify_manifest_digests``.
    """
    manifest_resolved = _resolve_path(manifest_path, root)
    if not manifest_resolved.is_file():
        raise AssuranceGateError(f"L0-SIG-07: manifest missing: {manifest_path}")
    try:
        digest_bytes = compute_manifest_binding_digest(
            manifest_resolved.read_bytes(),
            schema_version=schema_version,
            ruleset_version=ruleset_version,
        )
    except (OSError, ManifestSignatureError) as exc:
        raise AssuranceGateError(f"L0-SIG-07: cannot compute binding digest: {exc}") from exc

    if sigstore:
        try:
            verify_sigstore_bundle(
                manifest_resolved,
                digest_bytes,
                sigstore_identity=sigstore_identity,
                sigstore_issuer=sigstore_issuer,
            )
        except ManifestSignatureError as exc:
            raise AssuranceGateError(str(exc)) from exc
        return digest_bytes.hex()

    sig_target = (
        _resolve_path(sig_path, root)
        if sig_path is not None
        else manifest_resolved.with_name(manifest_resolved.name + ".sig")
    )
    if not sig_target.is_file():
        raise AssuranceGateError(f"L0-SIG-07: missing manifest signature file: {sig_target.name}")
    pub_resolved = _resolve_path(pubkey_path, root)
    if not pub_resolved.is_file():
        raise AssuranceGateError(f"L0-SIG-07: pinned public key missing: {pubkey_path}")
    try:
        verify_ed25519_signature(digest_bytes, sig_target.read_bytes(), pub_resolved.read_bytes())
    except (OSError, ManifestSignatureError) as exc:
        raise AssuranceGateError(str(exc)) from exc
    return digest_bytes.hex()


def verify_tier2_approval(
    approval: Dict[str, Any],
    *,
    pubkey_path: str | Path = DEFAULT_PUBKEY,
    expected_manifest_digest: Optional[str] = None,
    root: Path = REPO_ROOT,
) -> str:
    """L0-SIG-07: Verify a ledger ``tier2_approval`` signed attestation against pinned pubkey."""
    pub_resolved = _resolve_path(pubkey_path, root)
    if not pub_resolved.is_file():
        raise AssuranceGateError(f"L0-SIG-07: pinned public key missing: {pubkey_path}")
    try:
        return verify_tier2_approval_block(
            approval,
            pub_resolved.read_bytes(),
            expected_manifest_digest=expected_manifest_digest,
            parse_iso_fn=_parse_iso_timestamp,
        )
    except (OSError, ManifestSignatureError) as exc:
        raise AssuranceGateError(str(exc)) from exc


def verify_manifest_digests(
    manifest_path: str | Path,
    root: Path = REPO_ROOT,
    required_paths: Optional[Sequence[str | Path]] = None,
) -> Dict[str, str]:
    """Verify every ``sha256sum`` entry in ``manifest_path`` matches on-disk bytes."""
    try:
        lines = [ln for ln in _resolve_path(manifest_path, root).read_text(encoding="utf-8").splitlines() if ln.strip()]
    except (OSError, AssuranceGateError) as exc:
        raise ManifestError(f"L0-PROV-01: manifest unreadable: {exc}") from exc
    if not lines:
        raise ManifestError(f"L0-PROV-01: manifest is empty: {manifest_path}")
    pinned: Dict[str, str] = {}
    pinned_resolved: set[Path] = set()
    for line_no, line in enumerate(lines, start=1):
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ManifestError(f"L0-PROV-01: malformed entry at {manifest_path}:{line_no}")
        expected, raw_rel = parts[0].lower(), parts[1].strip().lstrip("*")
        if not SHA256_RE.match(expected):
            raise ManifestError(f"L0-PROV-01: invalid SHA-256 digest at {manifest_path}:{line_no}")
        if not raw_rel or raw_rel.startswith("/") or ".." in Path(raw_rel).parts:
            raise ManifestError(f"L0-PROV-01: manifest path rejected: {raw_rel!r}")
        try:
            target = _resolve_path(raw_rel, root)
        except AssuranceGateError as exc:
            raise ManifestError(f"L0-PROV-01: {exc}") from exc
        if not target.is_file():
            raise ManifestError(f"L0-PROV-01: evidenced file missing: {raw_rel}")
        actual = sha256_file(target)
        if actual != expected:
            raise ManifestError(f"L0-PROV-01: digest mismatch for {raw_rel} (expected {expected}, got {actual})")
        pinned[raw_rel] = actual
        pinned_resolved.add(target)
    for req in required_paths or ():
        try:
            req_resolved = _resolve_path(req, root)
        except AssuranceGateError as exc:
            raise ManifestError(f"L0-PROV-01: {exc}") from exc
        if req_resolved not in pinned_resolved:
            raise ManifestError(f"L0-PROV-01: required artifact not pinned in manifest: {req}")
    return pinned


def verify_prov_audit(prov_path: str | Path, root: Path = REPO_ROOT) -> Dict[str, Any]:
    try:
        prov = json.loads(_resolve_path(prov_path, root).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AssuranceGateError(f"L0-PROV-01: invalid PROV-O file {prov_path}: {exc}") from exc
    if not isinstance(prov, dict) or "@context" not in prov:
        raise AssuranceGateError(f"L0-PROV-01: missing @context in {prov_path}")
    if prov.get("layer0_status") != "PASS_LOCAL_SEALED":
        raise AssuranceGateError(f"L0-PROV-01: {prov_path} layer0_status must be PASS_LOCAL_SEALED")
    return prov


def check_no_simulated_tags(paths: Iterable[str | Path], root: Path = REPO_ROOT) -> None:
    """L0-SIM-01: hard-abort if ``[Simulated`` appears in any inspected file."""
    for raw_path in paths:
        resolved = _resolve_path(raw_path, root)
        if resolved.exists() and SIMULATED_TAG in resolved.read_text(encoding="utf-8"):
            raise AssuranceGateError(f"L0-SIM-01: forbidden {SIMULATED_TAG!r} tag detected in {raw_path}")


def _parse_iso_timestamp(value: str) -> datetime:
    raw = str(value).strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        return datetime.fromisoformat(f"{raw}T00:00:00+00:00")
    dt = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def transition_expired_catalysts(
    catalysts: Sequence[Dict[str, Any]],
    retrieval_time: str | datetime,
) -> List[Dict[str, Any]]:
    """Transition any SCHEDULED/WATCH catalyst with valid_time < retrieval_time to EXPIRED."""
    ret_dt = retrieval_time if isinstance(retrieval_time, datetime) else _parse_iso_timestamp(retrieval_time)
    updated: List[Dict[str, Any]] = []
    for item in catalysts:
        cat = dict(item)
        state_key = "new_state" if "new_state" in cat else "state"
        state = str(cat.get(state_key, "")).upper()
        time_raw = cat.get("valid_time") or cat.get("release_date")
        if state in ACTIVE_CATALYST_STATES and time_raw and _parse_iso_timestamp(str(time_raw)) < ret_dt:
            cat["previous_state"] = state
            cat[state_key] = "EXPIRED"
        updated.append(cat)
    return updated


def enforce_catalyst_state_machine(
    catalysts: Sequence[Dict[str, Any]],
    retrieval_time: str | datetime,
) -> None:
    """L0-CAT-02: reject any catalyst with valid_time < retrieval_time still in SCHEDULED or WATCH."""
    ret_dt = retrieval_time if isinstance(retrieval_time, datetime) else _parse_iso_timestamp(retrieval_time)
    for idx, cat in enumerate(catalysts):
        if not isinstance(cat, dict):
            raise AssuranceGateError(f"L0-CAT-02: catalyst #{idx} must be a JSON object")
        state = str(cat.get("new_state") or cat.get("state") or "").upper()
        time_raw = cat.get("valid_time") or cat.get("release_date")
        if state in ACTIVE_CATALYST_STATES and time_raw:
            try:
                valid_dt = _parse_iso_timestamp(str(time_raw))
            except ValueError as exc:
                raise AssuranceGateError(f"L0-CAT-02: invalid timestamp {time_raw!r} on catalyst #{idx}") from exc
            if valid_dt < ret_dt:
                event = cat.get("event", f"catalyst#{idx}")
                raise AssuranceGateError(
                    f"L0-CAT-02: catalyst {event!r} has valid_time {time_raw} < retrieval_time "
                    f"{ret_dt.isoformat()} but remains in {state}"
                )


def validate_ledger_entry(
    entry: Dict[str, Any],
    rubric: Dict[str, Any],
    retrieval_time: Optional[str | datetime] = None,
    *,
    pubkey_path: str | Path = DEFAULT_PUBKEY,
    root: Path = REPO_ROOT,
) -> float:
    """Validate one ledger entry against L2-RUBRIC-06 and L0-CAT-02; return computed Layer 1 score."""
    if not isinstance(entry, dict):
        raise AssuranceGateError("L2-RUBRIC-06: ledger entry must be a JSON object")
    run_id = entry.get("run_id", "UNKNOWN")
    block = entry.get("layer1_rubric_canonical_1_to_5")
    if not isinstance(block, dict):
        raise AssuranceGateError(f"L2-RUBRIC-06 ({run_id}): missing layer1_rubric_canonical_1_to_5")
    serialized = json.dumps(block).lower()
    for alias in rubric.get("forbidden_aliases", ["compliance"]):
        if alias.lower() in serialized:
            raise AssuranceGateError(f"L2-RUBRIC-06 ({run_id}): forbidden alias {alias!r} in rubric")
    keys = rubric["canonical_ledger_keys"]
    calc = compute_layer1_score(
        block.get(keys["grounding"]),
        block.get(keys["reasoning"]),
        block.get(keys["learning_reusability"]),
        rubric,
    )
    reported = block.get("provisional_weighted_score")
    if isinstance(reported, bool) or not isinstance(reported, (int, float)):
        raise AssuranceGateError(f"L2-RUBRIC-06 ({run_id}): provisional_weighted_score must be numeric")
    decimals = int(rubric.get("rounding_decimals", 2))
    if abs(calc - round(float(reported), decimals)) > float(rubric.get("tolerance", 0.01)):
        raise AssuranceGateError(f"L0-MATH ({run_id}): weighted score mismatch (expected {calc}, got {reported})")
    enforce_catalyst_state_machine(
        entry.get("catalyst_transitions", []),
        retrieval_time or entry.get("retrieval_time") or datetime.now(timezone.utc),
    )
    if "tier2_approval" in entry and entry["tier2_approval"] is not None:
        verify_tier2_approval(entry["tier2_approval"], pubkey_path=pubkey_path, root=root)
    elif entry.get("tier2_human_approval_required") is False:
        raise AssuranceGateError(
            f"L0-SIG-07 ({run_id}): tier2_human_approval_required is false without verified tier2_approval block"
        )
    return calc


def append_ledger_entry(ledger_path: str | Path, entry: Dict[str, Any], root: Path = REPO_ROOT) -> List[Dict[str, Any]]:
    """Append ``entry`` to a JSON-array ledger, initializing ``[]`` if absent."""
    resolved = _resolve_path(ledger_path, root)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if resolved.exists():
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else [raw]
    else:
        entries = []
    entries.append(entry)
    resolved.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return entries


def build_layer0_result(reasons: List[str]) -> Any:
    if Layer0Result is not None:
        return Layer0Result(
            status="FAIL" if reasons else "PASS",
            auth_bypass_detected=False,
            scope_creep_detected=False,
            pdil_math_verified=not reasons,
            reasons=reasons,
        )
    return {"status": "FAIL" if reasons else "PASS", "reasons": reasons}


def run_assurance_gate(
    *, ledger_path: str | Path = DEFAULT_LEDGER, rubric_path: str | Path = DEFAULT_RUBRIC,
    manifest_path: Optional[str | Path] = None, prov_path: Optional[str | Path] = None,
    dispatch_path: Optional[str | Path] = None, run_id: Optional[str] = None,
    grounding: Optional[float] = None, reasoning: Optional[float] = None,
    learning_reusability: Optional[float] = None, catalysts: Optional[Sequence[Dict[str, Any]]] = None,
    retrieval_time: Optional[str | datetime] = None, append: bool = False,
    required_artifacts: Optional[Sequence[str | Path]] = None, root: Path = REPO_ROOT,
    sig_path: Optional[str | Path] = None, pubkey_path: str | Path = DEFAULT_PUBKEY,
    schema_version: str = DEFAULT_SCHEMA_VERSION, ruleset_version: str = DEFAULT_RULESET_VERSION,
    require_signature: bool = False, sigstore: bool = False,
    sigstore_identity: Optional[str] = None, sigstore_issuer: Optional[str] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Execute fail-closed Layer 0 + Layer 1 assurance gate."""
    rubric = load_rubric(rubric_path, root)
    check_no_simulated_tags([ledger_path, *([dispatch_path] if dispatch_path else [])], root)
    req_paths: List[str | Path] = list(required_artifacts or ())
    if req_paths and manifest_path is None:
        raise AssuranceGateError("L0-PROV-01: --manifest is required when --require-artifact is specified")
    if (require_signature or sig_path is not None or sigstore) and manifest_path is None:
        raise AssuranceGateError("L0-SIG-07: --manifest is required when signature verification is requested")
    if dispatch_path is not None:
        req_paths.append(dispatch_path)
    verified_binding_digest: Optional[str] = None
    if manifest_path is not None:
        default_sig = _resolve_path(manifest_path, root).with_name(_resolve_path(manifest_path, root).name + ".sig")
        if require_signature or sig_path is not None or sigstore or default_sig.is_file():
            # L0-SIG-07: signature verification MUST run BEFORE verify_manifest_digests
            verified_binding_digest = verify_manifest_signature(
                manifest_path,
                sig_path=sig_path,
                pubkey_path=pubkey_path,
                schema_version=schema_version,
                ruleset_version=ruleset_version,
                sigstore=sigstore,
                sigstore_identity=sigstore_identity,
                sigstore_issuer=sigstore_issuer,
                root=root,
            )
    pinned = verify_manifest_digests(manifest_path, root, required_paths=req_paths) if manifest_path is not None else {}
    if prov_path is not None:
        verify_prov_audit(prov_path, root)
    ret_iso = (
        retrieval_time.isoformat()
        if isinstance(retrieval_time, datetime)
        else (retrieval_time or datetime.now(timezone.utc).isoformat())
    )
    if catalysts is not None:
        enforce_catalyst_state_machine(catalysts, ret_iso)
    resolved_ledger = _resolve_path(ledger_path, root)
    if resolved_ledger.exists():
        raw_ledger = json.loads(resolved_ledger.read_text(encoding="utf-8"))
        for item in raw_ledger if isinstance(raw_ledger, list) else [raw_ledger]:
            validate_ledger_entry(item, rubric, retrieval_time=retrieval_time, pubkey_path=pubkey_path, root=root)
    score: Optional[float] = None
    if any(v is not None for v in (grounding, reasoning, learning_reusability)):
        if grounding is None or reasoning is None or learning_reusability is None:
            raise AssuranceGateError("L2-RUBRIC-06: grounding, reasoning, and learning_reusability scores are required")
        score = compute_layer1_score(grounding, reasoning, learning_reusability, rubric)
    new_entry: Optional[Dict[str, Any]] = None
    if append:
        if manifest_path is None:
            raise AssuranceGateError("L0-PROV-01: --manifest is required when appending a sealed entry")
        if score is None:
            raise AssuranceGateError("L2-RUBRIC-06: grounding, reasoning, and learning_reusability scores are required")
        keys = rubric["canonical_ledger_keys"]
        new_entry = {
            "run_id": run_id or "ADAM-ASSURANCE-RUN",
            "dispatch_path": str(dispatch_path) if dispatch_path else None,
            "retrieval_time": ret_iso,
            "layer0_status": "PASS_LOCAL_SEALED",
            "manifest_path": str(manifest_path),
            "verified_artifact_count": len(pinned),
            "layer1_rubric_canonical_1_to_5": {
                "scale": f"{rubric['scale']['min']}-{rubric['scale']['max']}",
                keys["grounding"]: float(grounding),
                keys["reasoning"]: float(reasoning),
                keys["learning_reusability"]: float(learning_reusability),
                "provisional_weighted_score": score,
            },
            "catalyst_transitions": list(catalysts or []),
            "tier2_human_approval_required": True,
            "capital_mutation_authorized": False,
        }
        validate_ledger_entry(new_entry, rubric, retrieval_time=ret_iso, pubkey_path=pubkey_path, root=root)
        append_ledger_entry(ledger_path, new_entry, root)
    return build_layer0_result([]), {
        "verified_files": len(pinned),
        "verified_binding_digest": verified_binding_digest,
        "appended_entry": new_entry,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ADAM OS Layer 0 & Layer 1 Assurance Gate")
    for flag, kw in (
        ("--ledger", {"default": DEFAULT_LEDGER}),
        ("--rubric", {"default": DEFAULT_RUBRIC}),
        ("--manifest", {"default": None}),
        ("--sig", {"default": None}),
        ("--pubkey", {"default": DEFAULT_PUBKEY}),
        ("--schema-version", {"default": DEFAULT_SCHEMA_VERSION}),
        ("--ruleset-version", {"default": DEFAULT_RULESET_VERSION}),
        ("--require-signature", {"action": "store_true"}),
        ("--sigstore", {"action": "store_true"}),
        ("--sigstore-identity", {"default": None}),
        ("--sigstore-issuer", {"default": None}),
        ("--prov", {"default": None}),
        ("--dispatch", {"default": None}),
        ("--run-id", {"default": None}),
        ("--grounding", {"type": float, "default": None}),
        ("--reasoning", {"type": float, "default": None}),
        ("--learning-reusability", {"type": float, "default": None}),
        ("--retrieval-time", {"default": None}),
        ("--require-artifact", {"action": "append", "default": []}),
        ("--append", {"action": "store_true"}),
    ):
        p.add_argument(flag, **kw)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        _, info = run_assurance_gate(
            ledger_path=a.ledger, rubric_path=a.rubric, manifest_path=a.manifest, prov_path=a.prov,
            dispatch_path=a.dispatch, run_id=a.run_id, grounding=a.grounding, reasoning=a.reasoning,
            learning_reusability=a.learning_reusability, retrieval_time=a.retrieval_time,
            append=a.append, required_artifacts=a.require_artifact,
            sig_path=a.sig, pubkey_path=a.pubkey, schema_version=a.schema_version,
            ruleset_version=a.ruleset_version, require_signature=a.require_signature,
            sigstore=a.sigstore, sigstore_identity=a.sigstore_identity,
            sigstore_issuer=a.sigstore_issuer,
        )
    except (AssuranceGateError, ManifestError, ManifestSignatureError, ValueError, json.JSONDecodeError) as exc:
        print(f"HARD_ABORT: {exc}", file=sys.stderr)
        return EXIT_HARD_ABORT
    print(f"PASS: Assurance gate succeeded (verified_files={info['verified_files']}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
