#!/usr/bin/env python3
"""RECONCILE_PASS2 & PUBLISH_SEAL: ingest an operator loop bundle, enforce Pass-2 firewall, and seal.

Ingests an exported ``adam-loop-bundle-v{N}.json`` from ``showcase/adam_golden_snapshot_showcase.html``,
validates every NDJSON record against ``schemas/afos_bitemporal_v1.0.schema.json``, enforces the Pass-2
settlement firewall (never overwriting Pass-1 ``v1/`` archives; storing revisions under
``snapshots/<snapshot_id>/v{N}/``), writes canonical ``snapshot.jsonl`` + ``manifest.sha256`` using
identical SHA-256 canonicalization as the browser, verifies via ``evals/runner/eval_assurance_gate.py``,
and prints a fenced single-line JSONL patch block for pasting back into the UI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.runner.eval_assurance_gate import (  # noqa: E402
    AssuranceGateError,
    DEFAULT_PUBKEY,
    DEFAULT_RULESET_VERSION,
    EXIT_HARD_ABORT,
    ManifestError,
    SIMULATED_TAG,
    check_no_simulated_tags,
    load_private_key_material,
    sign_manifest_payload,
    verify_manifest_digests,
    verify_manifest_signature,
)

SCHEMA_VERSION = "afos-bitemporal-v1.0"
SCHEMA_PATH = REPO_ROOT / "schemas" / "afos_bitemporal_v1.0.schema.json"
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "snapshots"

_ISO_DATE_OR_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2}))?$")
_ISO_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")
_SNAPSHOT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class SchemaValidationError(ValueError):
    """Raised when an NDJSON record fails afos-bitemporal-v1.0 schema validation."""


class Pass2FirewallError(RuntimeError):
    """Raised when a Pass-2 settlement firewall invariant is violated (hard abort)."""


def load_schema(path: Path = SCHEMA_PATH) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


_SCHEMA_CACHE = load_schema()
QUARANTINED_SETTLEMENT_TAGS = frozenset(_SCHEMA_CACHE["x-quarantined-settlement-tags"])
FINAL_SETTLEMENT_TAGS = frozenset(_SCHEMA_CACHE["x-final-settlement-tags"])
VALID_ASSET_CLASSES = frozenset(_SCHEMA_CACHE["definitions"]["assetClass"]["enum"])
VALID_SETTLEMENT_TAGS = frozenset(_SCHEMA_CACHE["definitions"]["settlementTag"]["enum"])
VALID_MODES = frozenset(_SCHEMA_CACHE["definitions"]["invocationMode"]["enum"])
VALID_OPERATOR_TAGS = frozenset(
    _SCHEMA_CACHE["definitions"]["marketFeedRecord"]["properties"]["operator_tag"]["enum"]
)
VALID_CATALYST_STATES = frozenset(
    _SCHEMA_CACHE["definitions"]["marketFeedRecord"]["properties"]["catalyst_state"]["enum"]
)


def canonicalize_ndjson(text: str) -> str:
    """Canonicalize NDJSON identically to the browser: LF line endings, trimmed, no trailing newline."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def sha256_canonical(text: str) -> str:
    """Compute SHA-256 hex digest over LF-normalized, trimmed UTF-8 NDJSON (matches WebCrypto)."""
    return hashlib.sha256(canonicalize_ndjson(text).encode("utf-8")).hexdigest()


def serialize_ndjson(records: Sequence[Dict[str, Any]]) -> str:
    """Serialize records as compact single-line NDJSON with LF separators and no trailing newline."""
    return "\n".join(json.dumps(rec, separators=(",", ":"), ensure_ascii=False) for rec in records)


def parse_ndjson(text: str) -> List[Dict[str, Any]]:
    canonical = canonicalize_ndjson(text)
    if not canonical:
        raise SchemaValidationError("NDJSON payload is empty")
    records: List[Dict[str, Any]] = []
    for idx, line in enumerate(canonical.split("\n"), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SchemaValidationError(f"Line {idx}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise SchemaValidationError(f"Line {idx}: record must be a JSON object")
        records.append(obj)
    return records


def _validate_header_stdlib(rec: Dict[str, Any], schema: Dict[str, Any]) -> None:
    hdr_def = schema["definitions"]["headerRecord"]
    allowed = set(hdr_def["properties"].keys())
    required = set(hdr_def["required"])
    missing = required - set(rec.keys())
    if missing:
        raise SchemaValidationError(f"Header missing required keys: {sorted(missing)}")
    extra = set(rec.keys()) - allowed
    if extra:
        raise SchemaValidationError(f"Header has disallowed extra keys: {sorted(extra)}")
    if rec.get("record_type") != "header":
        raise SchemaValidationError("Header record_type must be 'header'")
    if rec.get("schema_version") != SCHEMA_VERSION:
        raise SchemaValidationError(f"Header schema_version must be {SCHEMA_VERSION!r}")
    if not isinstance(rec.get("snapshot_id"), str) or not _SNAPSHOT_ID_RE.match(rec["snapshot_id"]):
        raise SchemaValidationError(f"Invalid snapshot_id: {rec.get('snapshot_id')!r}")
    rev = rec.get("revision")
    if isinstance(rev, bool) or not isinstance(rev, int) or rev < 1:
        raise SchemaValidationError(f"Header revision must be integer >= 1 (got {rev!r})")
    if rec.get("mode") not in VALID_MODES:
        raise SchemaValidationError(f"Invalid header mode: {rec.get('mode')!r}")
    if not isinstance(rec.get("ts_recv"), str) or not _ISO_DT_RE.match(rec["ts_recv"]):
        raise SchemaValidationError(f"Invalid header ts_recv: {rec.get('ts_recv')!r}")
    parent_sha = rec.get("parent_sha256")
    if parent_sha is not None and (not isinstance(parent_sha, str) or not _SHA256_RE.match(parent_sha)):
        raise SchemaValidationError(f"Invalid header parent_sha256: {parent_sha!r}")


def _validate_feed_stdlib(rec: Dict[str, Any], schema: Dict[str, Any]) -> None:
    feed_def = schema["definitions"]["marketFeedRecord"]
    allowed = set(feed_def["properties"].keys())
    required = set(feed_def["required"])
    missing = required - set(rec.keys())
    if missing:
        raise SchemaValidationError(f"Feed record missing required keys: {sorted(missing)}")
    extra = set(rec.keys()) - allowed
    if extra:
        raise SchemaValidationError(f"Feed record has disallowed extra keys: {sorted(extra)}")
    sym = rec.get("symbol")
    if not isinstance(sym, str) or not (1 <= len(sym) <= 64):
        raise SchemaValidationError(f"Invalid symbol: {sym!r}")
    if rec.get("asset_class") not in VALID_ASSET_CLASSES:
        raise SchemaValidationError(f"Invalid asset_class for {sym}: {rec.get('asset_class')!r}")
    val = rec.get("value")
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise SchemaValidationError(f"Invalid value for {sym}: {val!r}")
    if not isinstance(rec.get("ts_event"), str) or not _ISO_DATE_OR_DT_RE.match(rec["ts_event"]):
        raise SchemaValidationError(f"Invalid ts_event for {sym}: {rec.get('ts_event')!r}")
    if not isinstance(rec.get("ts_recv"), str) or not _ISO_DT_RE.match(rec["ts_recv"]):
        raise SchemaValidationError(f"Invalid ts_recv for {sym}: {rec.get('ts_recv')!r}")
    if rec.get("settlement") not in VALID_SETTLEMENT_TAGS:
        raise SchemaValidationError(f"Invalid settlement for {sym}: {rec.get('settlement')!r}")
    src = rec.get("source")
    if not isinstance(src, str) or not src.strip():
        raise SchemaValidationError(f"Invalid source for {sym}: {src!r}")
    if "operator_tag" in rec and rec["operator_tag"] not in VALID_OPERATOR_TAGS:
        raise SchemaValidationError(f"Invalid operator_tag for {sym}: {rec['operator_tag']!r}")
    if "catalyst_state" in rec and rec["catalyst_state"] not in VALID_CATALYST_STATES:
        raise SchemaValidationError(f"Invalid catalyst_state for {sym}: {rec['catalyst_state']!r}")


def validate_record(record: Dict[str, Any], schema: Optional[Dict[str, Any]] = None) -> None:
    """Validate one NDJSON record against ``schemas/afos_bitemporal_v1.0.schema.json``."""
    active_schema = schema or _SCHEMA_CACHE
    if not isinstance(record, dict):
        raise SchemaValidationError("Record must be a JSON object")
    if record.get("record_type") == "header":
        _validate_header_stdlib(record, active_schema)
    else:
        _validate_feed_stdlib(record, active_schema)
    try:
        import jsonschema  # type: ignore[import-untyped]
    except ImportError:
        return
    validator = jsonschema.Draft7Validator(active_schema)
    errors = sorted(validator.iter_errors(record), key=lambda e: list(e.path))
    if errors:
        raise SchemaValidationError(f"JSON Schema validation failed: {errors[0].message}")


def validate_ndjson_records(
    records: Sequence[Dict[str, Any]],
    schema: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if not records:
        raise SchemaValidationError("NDJSON stream must contain at least a header record")
    header = records[0]
    if header.get("record_type") != "header":
        raise SchemaValidationError("Line 1 of NDJSON snapshot must be a header record")
    validate_record(header, schema)
    seen: set[str] = set()
    feeds: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records[1:], start=2):
        if rec.get("record_type") == "header":
            raise SchemaValidationError(f"Line {idx}: duplicate header record")
        validate_record(rec, schema)
        sym = rec["symbol"]
        if sym in seen:
            raise SchemaValidationError(f"Line {idx}: duplicate symbol {sym!r}")
        seen.add(sym)
        feeds.append(rec)
    return header, feeds


def merge_patch_records(
    base_feeds: Sequence[Dict[str, Any]],
    patches: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Upsert patch feed records keyed on ``symbol``, preserving bitemporal ``supersedes_ts_recv``."""
    ordered = [dict(rec) for rec in base_feeds]
    index_by_symbol = {rec["symbol"]: i for i, rec in enumerate(ordered)}
    applied: List[Dict[str, Any]] = []
    for raw_patch in patches:
        if raw_patch.get("record_type") == "header":
            continue
        patch = dict(raw_patch)
        sym = patch.get("symbol")
        if not sym:
            raise SchemaValidationError("Patch record missing required 'symbol' key")
        if sym in index_by_symbol:
            existing = ordered[index_by_symbol[sym]]
            merged = {**existing, **patch}
            if existing.get("ts_recv") and patch.get("ts_recv") and patch["ts_recv"] != existing["ts_recv"]:
                merged.setdefault("supersedes_ts_recv", existing["ts_recv"])
            ordered[index_by_symbol[sym]] = merged
            applied.append(merged)
        else:
            index_by_symbol[sym] = len(ordered)
            ordered.append(patch)
            applied.append(patch)
    return ordered, applied


def enforce_pass2_firewall(
    target_dir: Path,
    feeds: Sequence[Dict[str, Any]],
    *,
    mode: str = "RECONCILE_PASS2",
    require_all_final: bool = False,
) -> None:
    """Enforce Pass-2 immutability and settlement quarantine rules."""
    dir_name = target_dir.name.lower()
    if dir_name == "v1" or "pass1" in dir_name:
        raise Pass2FirewallError(
            f"PASS2_FIREWALL: refused to write into immutable Pass-1 archive path: {target_dir}"
        )
    if (target_dir / "snapshot.jsonl").exists() or (target_dir / "manifest.sha256").exists():
        raise Pass2FirewallError(
            f"PASS2_FIREWALL: refused to overwrite existing immutable revision directory: {target_dir}"
        )
    quarantined = [
        f"{rec['symbol']}={rec['settlement']}"
        for rec in feeds
        if rec.get("settlement") in QUARANTINED_SETTLEMENT_TAGS
    ]
    if quarantined and (require_all_final or mode == "PUBLISH_SEAL"):
        raise Pass2FirewallError(
            "PASS2_FIREWALL: cannot seal with quarantined settlement tags remaining: "
            + ", ".join(quarantined)
        )


def write_revision_and_manifest(
    target_dir: Path,
    ndjson_text: str,
    *,
    root: Path = REPO_ROOT,
) -> Tuple[Path, Path, str]:
    """Write canonical ``snapshot.jsonl`` (LF, trimmed, no trailing newline) and ``manifest.sha256``."""
    canonical = canonicalize_ndjson(ndjson_text)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = target_dir / "snapshot.jsonl"
    manifest_path = target_dir / "manifest.sha256"
    snapshot_path.write_bytes(canonical.encode("utf-8"))
    rel_snapshot = snapshot_path.resolve().relative_to(root.resolve()).as_posix()
    manifest_path.write_text(f"{digest}  {rel_snapshot}\n", encoding="utf-8")
    return snapshot_path, manifest_path, digest


def verify_publish_seal(
    manifest_path: Path,
    snapshot_path: Path,
    *,
    root: Path = REPO_ROOT,
    pubkey_path: str | Path = DEFAULT_PUBKEY,
    schema_version: str = SCHEMA_VERSION,
    ruleset_version: str = DEFAULT_RULESET_VERSION,
    require_signature: bool = False,
    sigstore: bool = False,
) -> Dict[str, str]:
    """Delegate signature (L0-SIG-07), simulated-tag, and digest verification to ``eval_assurance_gate``."""
    check_no_simulated_tags([snapshot_path, manifest_path], root=root)
    sig_path = manifest_path.with_name(manifest_path.name + ".sig")
    if require_signature or sigstore or sig_path.is_file():
        verify_manifest_signature(
            manifest_path,
            sig_path=sig_path if sig_path.is_file() else None,
            pubkey_path=pubkey_path,
            schema_version=schema_version,
            ruleset_version=ruleset_version,
            sigstore=sigstore,
            root=root,
        )
    return verify_manifest_digests(manifest_path, root=root, required_paths=[snapshot_path])


def format_fenced_patch_block(records: Sequence[Dict[str, Any]]) -> str:
    """Format single-line JSONL patch records inside a fenced ``jsonl`` block for UI ingestion."""
    return "```jsonl\n" + serialize_ndjson(records) + "\n```"


def apply_loop_bundle(
    bundle_path: Path,
    *,
    snapshots_root: Path = DEFAULT_SNAPSHOTS_DIR,
    root: Path = REPO_ROOT,
    mode: str = "RECONCILE_PASS2",
    seal: bool = False,
    target_revision: Optional[int] = None,
    seal_key: Optional[str] = None,
    pubkey_path: str | Path = DEFAULT_PUBKEY,
    ruleset_version: str = DEFAULT_RULESET_VERSION,
    require_signature: bool = False,
    sigstore: bool = False,
) -> Dict[str, Any]:
    """Ingest an exported loop bundle, validate, enforce firewall, write revision, and verify."""
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    raw_ndjson: Optional[str] = None
    if "ndjson" in bundle and isinstance(bundle["ndjson"], str):
        raw_ndjson = bundle["ndjson"]
        base_records = parse_ndjson(raw_ndjson)
    elif "records" in bundle and isinstance(bundle["records"], list):
        base_records = bundle["records"]
    else:
        raise SchemaValidationError("Loop bundle must include 'ndjson' string or 'records' list")

    base_header, base_feeds = validate_ndjson_records(base_records)
    base_sha256 = (
        sha256_canonical(raw_ndjson)
        if raw_ndjson is not None
        else sha256_canonical(serialize_ndjson([base_header, *base_feeds]))
    )

    raw_patches: List[Dict[str, Any]] = []
    for item in bundle.get("patches", []):
        if isinstance(item, str):
            raw_patches.extend(parse_ndjson(item))
        elif isinstance(item, dict):
            raw_patches.append(item)
    if not raw_patches:
        for fb in bundle.get("operator_feedback", []):
            if isinstance(fb, dict) and isinstance(fb.get("patch"), dict):
                patch_obj = dict(fb["patch"])
                if fb.get("tag") in VALID_OPERATOR_TAGS and "operator_tag" not in patch_obj:
                    patch_obj["operator_tag"] = fb["tag"]
                raw_patches.append(patch_obj)

    merged_feeds, applied_patches = merge_patch_records(base_feeds, raw_patches)
    next_rev = target_revision or int(bundle.get("target_revision") or (base_header["revision"] + 1))
    effective_mode = "PUBLISH_SEAL" if seal else mode
    pass_stage = "SEALED" if effective_mode == "PUBLISH_SEAL" else "PASS2_RECONCILED"

    new_header: Dict[str, Any] = {
        "record_type": "header",
        "schema_version": SCHEMA_VERSION,
        "snapshot_id": base_header["snapshot_id"],
        "revision": next_rev,
        "mode": effective_mode,
        "ts_recv": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pass_stage": pass_stage,
        "parent_revision": base_header["revision"],
        "parent_sha256": base_sha256,
    }
    if bundle.get("operator"):
        new_header["operator"] = str(bundle["operator"])
    if isinstance(base_header.get("provenance"), dict):
        new_header["provenance"] = dict(base_header["provenance"])

    all_records = [new_header, *merged_feeds]
    validate_ndjson_records(all_records)

    target_dir = snapshots_root / base_header["snapshot_id"] / f"v{next_rev}"
    enforce_pass2_firewall(
        target_dir,
        merged_feeds,
        mode=effective_mode,
        require_all_final=seal or effective_mode == "PUBLISH_SEAL",
    )

    ndjson_text = serialize_ndjson(all_records)
    if SIMULATED_TAG in ndjson_text:
        raise AssuranceGateError(f"L0-SIM-01: forbidden {SIMULATED_TAG!r} tag detected in revision payload")
    snapshot_path, manifest_path, digest = write_revision_and_manifest(
        target_dir, ndjson_text, root=root
    )
    raw_key = seal_key if seal_key is not None else os.environ.get("ADAM_SEAL_KEY")
    sig_path: Optional[Path] = None
    binding_digest: Optional[str] = None
    try:
        if raw_key:
            key_pem = load_private_key_material(raw_key)
            sig_path, binding_digest, _ = sign_manifest_payload(
                manifest_path,
                key_pem,
                schema_version=SCHEMA_VERSION,
                ruleset_version=ruleset_version,
                root=root,
            )
        pinned = verify_publish_seal(
            manifest_path,
            snapshot_path,
            root=root,
            pubkey_path=pubkey_path,
            schema_version=SCHEMA_VERSION,
            ruleset_version=ruleset_version,
            require_signature=require_signature,
            sigstore=sigstore,
        )
    except Exception:
        snapshot_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        if sig_path is not None:
            sig_path.unlink(missing_ok=True)
        if target_dir.exists() and not any(target_dir.iterdir()):
            target_dir.rmdir()
        raise
    patch_block = format_fenced_patch_block([new_header, *applied_patches])
    return {
        "snapshot_id": base_header["snapshot_id"],
        "revision": next_rev,
        "mode": effective_mode,
        "snapshot_path": snapshot_path,
        "manifest_path": manifest_path,
        "sig_path": sig_path,
        "binding_digest": binding_digest,
        "sha256": digest,
        "verified_files": len(pinned),
        "applied_count": len(applied_patches),
        "patch_block": patch_block,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reconcile and seal an ADAM Golden Snapshot loop bundle.")
    p.add_argument("bundle", type=Path, help="Path to exported adam-loop-bundle-v{N}.json")
    p.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)
    p.add_argument("--root", type=Path, default=REPO_ROOT)
    p.add_argument("--mode", choices=["RECONCILE_PASS2", "PUBLISH_SEAL"], default="RECONCILE_PASS2")
    p.add_argument("--seal", action="store_true", help="Enforce PUBLISH_SEAL (zero quarantined tags)")
    p.add_argument("--target-revision", type=int, default=None)
    p.add_argument("--pubkey", default=DEFAULT_PUBKEY)
    p.add_argument("--ruleset-version", default=DEFAULT_RULESET_VERSION)
    p.add_argument("--require-signature", action="store_true")
    p.add_argument("--sigstore", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = apply_loop_bundle(
            args.bundle,
            snapshots_root=args.snapshots_dir,
            root=args.root,
            mode=args.mode,
            seal=args.seal,
            target_revision=args.target_revision,
            pubkey_path=args.pubkey,
            ruleset_version=args.ruleset_version,
            require_signature=args.require_signature,
            sigstore=args.sigstore,
        )
    except (SchemaValidationError, Pass2FirewallError, AssuranceGateError, ManifestError, OSError) as exc:
        print(f"HARD_ABORT: {exc}", file=sys.stderr)
        return EXIT_HARD_ABORT
    print(
        f"PASS: wrote {result['snapshot_path']} (rev=v{result['revision']}, "
        f"sha256={result['sha256']}, verified={result['verified_files']})"
    )
    print(result["patch_block"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
