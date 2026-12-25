#!/usr/bin/env python3
"""Deterministic CLI scorer for ``track_record.jsonl`` (Automation layer — no LLM).

Optionally resolves due forecasts against a bitemporal ``ObservationStore``, verifies the
hash chain, computes out-of-sample Brier/CRPS/ECE/abstention/drift metrics, and emits a
``track_record_telemetry.v1`` JSON snapshot for ``apps/studio/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adam.core.adapters.local import FileHaltLatch  # noqa: E402
from src.adam.core.observation_store import ObservationStore  # noqa: E402
from src.adam.core.track_record import TrackRecordLedger  # noqa: E402

PASS, HOLD, FAIL = 0, 2, 4


def _parse_as_of(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    dt = datetime.fromisoformat(normalized)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score out-of-sample track_record.jsonl")
    parser.add_argument("--ledger", type=Path, required=True, help="Path to track_record.jsonl")
    parser.add_argument("--observations", type=Path, default=None, help="Optional ObservationStore (.jsonl/.sqlite)")
    parser.add_argument("--as-of", type=str, default=None, help="ISO-8601 UTC timestamp cutoff")
    parser.add_argument("--out", type=Path, default=None, help="Write track_record_telemetry.v1 JSON here")
    parser.add_argument("--top-misses", type=int, default=5, help="Number of worst misses to include")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit 2 (HOLD) if drift alert is active")
    args = parser.parse_args(argv)

    if FileHaltLatch(REPO_ROOT / ".adam_halt").is_halted():
        print("HOLD: .adam_halt kill latch is active", file=sys.stderr)
        return HOLD

    if args.out is not None:
        out_resolved = args.out.resolve()
        protected = [args.ledger.resolve()]
        if args.observations is not None:
            protected.append(args.observations.resolve())
        if out_resolved in protected:
            print("FAIL: --out must not overwrite --ledger or --observations", file=sys.stderr)
            return FAIL

    as_of = _parse_as_of(args.as_of)
    ledger = TrackRecordLedger(args.ledger)

    newly_resolved = 0
    if args.observations is not None and args.observations.exists():
        store = ObservationStore.open(args.observations)
        newly_resolved = len(ledger.resolve_from_observation_store(store, as_of=as_of))

    artifact = ledger.to_studio_artifact(as_of=as_of, top_misses=args.top_misses)
    artifact["newly_resolved_in_run"] = newly_resolved

    payload = json.dumps(artifact, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)

    overall = artifact.get("overall") or {}
    binary = overall.get("binary") or {}
    cont_drift = overall.get("continuous_drift") or {}
    drift = bool(
        (binary.get("drift_page_hinkley") or {}).get("drift_detected")
        or (binary.get("drift_rolling") or {}).get("drift_detected")
        or (binary.get("psi") or {}).get("severity") == "alert"
        or cont_drift.get("drift_detected")
    )
    if args.fail_on_drift and drift:
        return HOLD
    return PASS


if __name__ == "__main__":
    raise SystemExit(run_cli())
