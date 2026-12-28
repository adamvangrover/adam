"""Look up evidence by envelope ID, observation ID, source ID, instrument ID or SHA-256, and say whether it can be used."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.adam.core.tools.common import REPO_ROOT, file_sha256, prov

ENVELOPES = "reports/market_mayhem/**/*.prov.json"
OBSERVATIONS = "state/observations.jsonl"
FILE_GLOBS = ("data/filings/**/*.json", "data/observed/*.json", "data/snapshots/*.jsonl", "reports/market_mayhem/*/*")
# Snapshots are simulated ticks, and report files can hold pending evidence, so a hash match does not make them usable.
USABLE_FILES = ("data/filings/", "data/observed/")
USABLE_CLASSES = ("OBSERVED", "CALCULATED")
MAX_RECORDS = 20


def _envelopes(root: Path, key: str) -> list[dict[str, Any]]:
    found = []
    for path in sorted(root.glob(ENVELOPES)):
        for envelope in json.loads(path.read_text(encoding="utf-8")).get("evidence_envelopes", []):
            if key not in (envelope.get("envelope_id"), envelope.get("artifact_sha256")):
                continue
            payload = envelope.get("payload") or {}
            usable = (envelope.get("epistemic_class") in USABLE_CLASSES and payload.get("value") is not None
                      and bool(envelope.get("artifact_sha256")) and bool(envelope.get("canonical_uri")))
            found.append({"kind": "envelope", "path": str(path.relative_to(root)), "usable": usable, "record": envelope})
    return found


def _observations(root: Path, key: str) -> list[dict[str, Any]]:
    path = root / OBSERVATIONS
    if not path.is_file():
        return []
    found = []
    events = [json.loads(line).get("event", {}) for line in filter(None, path.read_text(encoding="utf-8").splitlines())]
    replaced = {(event.get("observation") or {}).get("supersedes") for event in events} - {None}
    for event in events:
        obs = event.get("observation")
        if not obs:
            continue
        source = obs.get("source") or {}
        if key not in (event.get("observation_id"), source.get("source_id"), source.get("artifact_sha256"), obs.get("instrument_id"), obs.get("field")):
            continue
        usable = (obs.get("kind") == "observed" and not obs.get("contested") and not obs.get("missing")
                  and event.get("observation_id") not in replaced
                  and bool(source.get("artifact_sha256")))
        found.append({"kind": "observation", "path": OBSERVATIONS, "usable": usable, "record": obs})
    return found


def _files(root: Path, key: str) -> list[dict[str, Any]]:
    if len(key) != 64:
        return []
    paths = sorted({path for pattern in FILE_GLOBS for path in root.glob(pattern) if path.is_file()})
    matches = [path.relative_to(root).as_posix() for path in paths if file_sha256(path) == key]
    return [{"kind": "file", "path": rel, "usable": rel.startswith(USABLE_FILES), "record": {"sha256": key}} for rel in matches]


def lookup(evidence_id: str, *, root: Path = REPO_ROOT) -> dict[str, Any]:
    """FOUND, NOT_USABLE (pending, contested or unhashed), NOT_FOUND or ERROR. Only FOUND may back an observed claim."""
    key = evidence_id.strip().removeprefix("sha256:")
    out: dict[str, Any] = {"evidence_id": evidence_id, "status": "NOT_FOUND", "usable": False, "record_count": 0, "records": []}
    if not key:
        return {**out, "status": "ERROR", "reason": "evidence_id is empty", "prov_o_audit_trail": prov("evidence_lookup", evidence_id, [])}
    try:
        records = _envelopes(root, key) + _observations(root, key) + _files(root, key)
    except (OSError, ValueError, AttributeError) as exc:
        return {**out, "status": "ERROR", "reason": f"evidence registry is unreadable: {exc}",
                "prov_o_audit_trail": prov("evidence_lookup", evidence_id, [])}
    usable = any(record["usable"] for record in records)
    return {**out, "status": "FOUND" if usable else "NOT_USABLE" if records else "NOT_FOUND", "usable": usable,
            "record_count": len(records), "records": records[-MAX_RECORDS:],
            "prov_o_audit_trail": prov("evidence_lookup", evidence_id, sorted({record["path"] for record in records}))}
