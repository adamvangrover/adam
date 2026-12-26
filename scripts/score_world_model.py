#!/usr/bin/env python3
"""Reconcile world-model predictions against sealed golden snapshots and resolved catalysts.

Joins ``logs/world_model_predictions.jsonl`` with:
1. Resolved catalysts in ``logs/decision_assurance_ledger.json``
2. Sealed golden snapshots in ``snapshots/<id>/v*/snapshot.jsonl`` (with ``manifest.sha256``)

Produces outcome labels and a calibration report containing Brier score,
Expected Calibration Error (ECE), and per-fidelity accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.engine.world_model.calibration import CalibrationModel

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = REPO_ROOT / "logs" / "world_model_predictions.jsonl"
DEFAULT_LEDGER = REPO_ROOT / "logs" / "decision_assurance_ledger.json"
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "snapshots"

RESOLVED_CATALYST_STATES = frozenset(
    {"RESOLVED", "TRIGGERED", "TRIGGERED_PENDING_TIER2_APPROVAL", "EXPIRED"}
)


def load_predictions(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        records.append(json.loads(raw))
    return records


def load_resolved_catalysts(ledger_path: Path) -> List[Dict[str, Any]]:
    if not ledger_path.is_file():
        return []
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict) and isinstance(raw.get("entries"), list):
        entries = raw["entries"]
    else:
        entries = [raw]
    resolved: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        run_id = entry.get("run_id", "UNKNOWN")
        # Direct state_hash -> resolved_outcome ledger entries
        if entry.get("state_hash") is not None and entry.get("resolved_outcome") is not None:
            resolved.append(
                {
                    "run_id": run_id,
                    "state_hash": str(entry["state_hash"]),
                    "outcome_label": 1 if bool(entry["resolved_outcome"]) else 0,
                    "event": str(entry.get("event") or entry["state_hash"]),
                }
            )
        for cat in entry.get("catalyst_transitions", []):
            if not isinstance(cat, dict):
                continue
            state = str(cat.get("new_state") or cat.get("state") or "").upper()
            if state in RESOLVED_CATALYST_STATES:
                resolved.append({"run_id": run_id, **cat})
    return resolved


def _verify_snapshot_manifest(manifest_path: Path, snapshot_file: Path) -> bool:
    if not manifest_path.is_file():
        return False
    expected_hash: Optional[str] = None
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[1].lstrip("*").endswith(snapshot_file.name):
            expected_hash = parts[0].lower()
            break
    if not expected_hash:
        return False
    actual = hashlib.sha256(snapshot_file.read_bytes()).hexdigest()
    return actual == expected_hash


def load_sealed_snapshots(snapshots_dir: Path) -> List[Dict[str, Any]]:
    if not snapshots_dir.is_dir():
        return []
    records: List[Dict[str, Any]] = []
    for snapshot_file in sorted(snapshots_dir.rglob("snapshot.jsonl")):
        manifest_path = snapshot_file.parent / "manifest.sha256"
        if not _verify_snapshot_manifest(manifest_path, snapshot_file):
            continue
        snapshot_id = snapshot_file.parent.parent.name
        for line in snapshot_file.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if isinstance(obj, dict):
                obj.setdefault("snapshot_id", snapshot_id)
                records.append(obj)
    return records


def infer_direction(payload: Any) -> Optional[str]:
    """Extract normalized directional call ('bullish' | 'bearish') from a prediction or outcome."""
    if isinstance(payload, dict):
        if payload.get("direction"):
            d = str(payload["direction"]).strip().lower()
            if d in ("bullish", "up", "positive", "long"):
                return "bullish"
            if d in ("bearish", "down", "negative", "short"):
                return "bearish"
        sim_log = payload.get("simulation_log")
        if isinstance(sim_log, dict):
            impacts = sim_log.get("direct_impacts") or []
            total_shock = sum(float(i.get("shock", 0.0)) for i in impacts if isinstance(i, dict))
            if total_shock < 0:
                return "bearish"
            if total_shock > 0:
                return "bullish"
        text = str(payload.get("emergent_dynamics") or payload.get("outcome") or payload.get("status") or "").lower()
    else:
        text = str(payload).lower()

    if any(tok in text for tok in ("bearish", "contraction", "panic", "hike", "below", "breach", "drop", "down", "- ")):
        return "bearish"
    if any(tok in text for tok in ("bullish", "expansion", "euphoric", "rally", "cut", "above", "up")):
        return "bullish"
    return None


def _match_catalyst(pred: Dict[str, Any], catalysts: Sequence[Dict[str, Any]]) -> Optional[Tuple[int, str]]:
    state_hash = str(pred.get("state_hash") or "").strip()
    catalyst_id = str(pred.get("catalyst_id") or "").strip().lower()
    target = str(pred.get("target") or "").strip().lower()
    pred_dir = infer_direction(pred.get("prediction"))

    def _score_catalyst(cat: Dict[str, Any]) -> Optional[Tuple[int, str]]:
        event_name = str(cat.get("event") or "").strip()
        cat_hash = str(cat.get("state_hash") or "").strip()
        if "outcome_label" in cat and cat["outcome_label"] in (0, 1):
            return int(cat["outcome_label"]), event_name or cat_hash
        realized_dir = infer_direction(cat)
        if pred_dir is not None and realized_dir is not None:
            return (1 if pred_dir == realized_dir else 0), event_name or cat_hash
        return None

    # Pass 1: exact state_hash match always wins over fuzzy text matching
    if state_hash:
        for cat in catalysts:
            cat_hash = str(cat.get("state_hash") or "").strip()
            if cat_hash and state_hash == cat_hash:
                scored = _score_catalyst(cat)
                if scored is not None:
                    return scored

    # Pass 2: fuzzy fallback only against catalysts without a conflicting state_hash
    for cat in catalysts:
        cat_hash = str(cat.get("state_hash") or "").strip()
        if state_hash and cat_hash and state_hash != cat_hash:
            continue
        event_l = str(cat.get("event") or "").strip().lower()
        matched = (catalyst_id and catalyst_id in event_l) or (target and target in event_l)
        if not matched:
            continue
        scored = _score_catalyst(cat)
        if scored is not None:
            return scored
    return None


def _derive_snapshot_direction(
    records: Sequence[Dict[str, Any]],
    pred_ts: str = "",
) -> Optional[Tuple[str, str]]:
    """Derive realized direction from canonical timestamped `value` observations.

    Deduplicates identical ``(timestamp, value)`` prints across snapshot revisions and
    requires at least one observation strictly after ``pred_ts`` when ``pred_ts`` is set.
    """
    seen: set[Tuple[str, float]] = set()
    numeric_obs: List[Tuple[str, float, str]] = []
    for rec in records:
        val = rec.get("value")
        if val is None or isinstance(val, bool):
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        ts = str(rec.get("ts_recv") or rec.get("timestamp") or rec.get("ts") or "")
        key = (ts, fval)
        if key in seen:
            continue
        seen.add(key)
        label = str(rec.get("snapshot_id") or rec.get("symbol") or rec.get("ticker") or "")
        numeric_obs.append((ts, fval, label))
    if len(numeric_obs) >= 2:
        numeric_obs.sort(key=lambda item: item[0])
        if pred_ts and not any(obs_ts > pred_ts for obs_ts, _, _ in numeric_obs if obs_ts):
            return None
        delta = numeric_obs[-1][1] - numeric_obs[0][1]
        return ("bullish" if delta >= 0 else "bearish"), numeric_obs[-1][2]
    return None


def _match_snapshot(pred: Dict[str, Any], snapshots: Sequence[Dict[str, Any]]) -> Optional[Tuple[int, str]]:
    snap_id = str(pred.get("snapshot_id") or "").strip()
    target = str(pred.get("target") or "").strip().upper()
    state_hash = str(pred.get("state_hash") or "").strip()
    pred_dir = infer_direction(pred.get("prediction"))

    def _rec_symbol(rec: Dict[str, Any]) -> str:
        return str(rec.get("symbol") or rec.get("ticker") or rec.get("entity") or "").upper()

    def _score_record(rec: Dict[str, Any]) -> Optional[Tuple[int, str]]:
        rec_snap = str(rec.get("snapshot_id") or "")
        rec_sym = _rec_symbol(rec)
        if "outcome_label" in rec and rec["outcome_label"] in (0, 1):
            return int(rec["outcome_label"]), rec_snap or rec_sym
        if "realized_return" in rec:
            realized_dir = "bullish" if float(rec["realized_return"]) >= 0 else "bearish"
            if pred_dir is not None:
                return (1 if pred_dir == realized_dir else 0), rec_snap or rec_sym
        if "baseline_value" in rec and "value" in rec:
            try:
                delta = float(rec["value"]) - float(rec["baseline_value"])
                realized_dir = "bullish" if delta >= 0 else "bearish"
                if pred_dir is not None:
                    return (1 if pred_dir == realized_dir else 0), rec_snap or rec_sym
            except (TypeError, ValueError):
                pass
        realized_dir = infer_direction(rec)
        if pred_dir is not None and realized_dir is not None:
            return (1 if pred_dir == realized_dir else 0), rec_snap or rec_sym
        return None

    pred_ts = str(pred.get("ts_recv") or "").strip()

    # Pass 1: exact state_hash
    if state_hash:
        for rec in snapshots:
            if rec.get("state_hash") == state_hash:
                scored = _score_record(rec)
                if scored is not None:
                    return scored

    # Pass 2: scoped snapshot_id (+ target if both provided)
    if snap_id:
        scoped = [
            rec for rec in snapshots
            if str(rec.get("snapshot_id") or "") == snap_id
            and (not target or not _rec_symbol(rec) or _rec_symbol(rec) == target)
        ]
        for rec in scoped:
            scored = _score_record(rec)
            if scored is not None:
                return scored
        derived = _derive_snapshot_direction(scoped, pred_ts=pred_ts)
        if derived is not None and pred_dir is not None:
            realized_dir, matched_id = derived
            return (1 if pred_dir == realized_dir else 0), matched_id or snap_id
        return None

    # Pass 3: target-only match when no snapshot_id was specified
    if target:
        target_recs = [rec for rec in snapshots if _rec_symbol(rec) == target]
        for rec in target_recs:
            scored = _score_record(rec)
            if scored is not None:
                return scored
        derived = _derive_snapshot_direction(target_recs, pred_ts=pred_ts)
        if derived is not None and pred_dir is not None:
            realized_dir, matched_id = derived
            return (1 if pred_dir == realized_dir else 0), matched_id or target
    return None


def reconcile_predictions(
    predictions: Sequence[Dict[str, Any]],
    catalysts: Sequence[Dict[str, Any]],
    snapshots: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Join prediction records with resolved catalysts or sealed golden snapshots."""
    labeled: List[Dict[str, Any]] = []
    for pred in predictions:
        if pred.get("mock_mode") is True or (
            isinstance(pred.get("prediction"), dict) and pred["prediction"].get("mock_mode") is True
        ):
            continue
        match = _match_catalyst(pred, catalysts)
        join_source = "catalyst"
        if match is None:
            match = _match_snapshot(pred, snapshots)
            join_source = "golden_snapshot"
        if match is None:
            continue
        outcome, matched_id = match
        conf = max(0.0, min(1.0, float(pred.get("confidence", 0.5))))
        raw_conf_val = pred.get("raw_confidence")
        raw_conf = (
            max(0.0, min(1.0, float(raw_conf_val)))
            if raw_conf_val is not None
            else (None if pred.get("calibrated") else conf)
        )
        labeled.append(
            {
                "ts_recv": pred.get("ts_recv"),
                "state_hash": pred.get("state_hash"),
                "fidelity": str(pred.get("fidelity", "UNKNOWN")),
                "depth": int(pred.get("depth", 1)),
                "confidence": conf,
                "raw_confidence": raw_conf,
                "calibrated": bool(pred.get("calibrated", False)),
                "outcome": int(outcome),
                "brier_term": round((conf - outcome) ** 2, 6),
                "join_source": join_source,
                "matched_id": matched_id,
            }
        )
    return labeled


def compute_brier_score(records: Sequence[Dict[str, Any]]) -> Optional[float]:
    if not records:
        return None
    total = sum((float(r["confidence"]) - int(r["outcome"])) ** 2 for r in records)
    return round(total / len(records), 6)


def compute_ece(records: Sequence[Dict[str, Any]], num_bins: int = 10) -> Optional[float]:
    if not records:
        return None
    bins: List[List[Dict[str, Any]]] = [[] for _ in range(max(1, num_bins))]
    for rec in records:
        conf = max(0.0, min(1.0, float(rec["confidence"])))
        idx = min(len(bins) - 1, int(conf * len(bins)))
        bins[idx].append(rec)

    n = len(records)
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(float(r["confidence"]) for r in bucket) / len(bucket)
        avg_acc = sum(int(r["outcome"]) for r in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return round(ece, 6)


def build_calibration_report(
    predictions: Sequence[Dict[str, Any]],
    labeled: Sequence[Dict[str, Any]],
    num_bins: int = 10,
) -> Dict[str, Any]:
    by_fidelity_all: Dict[str, int] = defaultdict(int)
    for pred in predictions:
        by_fidelity_all[str(pred.get("fidelity", "UNKNOWN"))] += 1

    by_fidelity_labeled: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in labeled:
        by_fidelity_labeled[rec["fidelity"]].append(rec)

    per_fidelity: Dict[str, Dict[str, Any]] = {}
    for fid in sorted(set(by_fidelity_all) | set(by_fidelity_labeled)):
        group = by_fidelity_labeled.get(fid, [])
        per_fidelity[fid] = {
            "total_predictions": by_fidelity_all.get(fid, 0),
            "matched_predictions": len(group),
            "accuracy": round(sum(r["outcome"] for r in group) / len(group), 6) if group else None,
            "brier_score": compute_brier_score(group),
            "ece": compute_ece(group, num_bins=num_bins),
            "mean_confidence": round(sum(r["confidence"] for r in group) / len(group), 6) if group else None,
        }

    overall_accuracy = round(sum(r["outcome"] for r in labeled) / len(labeled), 6) if labeled else None
    return {
        "total_predictions": len(predictions),
        "matched_predictions": len(labeled),
        "unmatched_predictions": len(predictions) - len(labeled),
        "overall_accuracy": overall_accuracy,
        "brier_score": compute_brier_score(labeled),
        "ece": compute_ece(labeled, num_bins=num_bins),
        "per_fidelity": per_fidelity,
        "labeled_records": list(labeled),
    }


def fit_and_save_calibration(
    labeled: Sequence[Dict[str, Any]],
    output_path: Path,
    num_bins: int = 10,
    min_samples: int = 10,
) -> CalibrationModel:
    """Fit a CalibrationModel from labeled reconciliation records and persist it as JSON."""
    model = CalibrationModel.fit(
        labeled_records=labeled,
        num_bins=num_bins,
        min_samples_for_calibration=min_samples,
    )
    model.save(output_path)
    return model


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score and calibrate AdamWorldModel predictions.")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--fit-calibration", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    predictions = load_predictions(args.predictions)
    catalysts = load_resolved_catalysts(args.ledger)
    snapshots = load_sealed_snapshots(args.snapshots_dir)
    labeled = reconcile_predictions(predictions, catalysts, snapshots)
    report = build_calibration_report(predictions, labeled, num_bins=args.bins)

    if args.fit_calibration is not None:
        model = fit_and_save_calibration(
            labeled=labeled,
            output_path=args.fit_calibration,
            num_bins=args.bins,
            min_samples=args.min_samples,
        )
        report["calibration_artifact"] = {
            "path": str(args.fit_calibration),
            "is_fitted": model.is_fitted,
            "sample_count": model.sample_count,
            "brier_before": model.brier_before,
            "brier_after": model.brier_after,
            "ece_before": model.ece_before,
            "ece_after": model.ece_after,
        }

    serialized = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    sys.exit(main())
