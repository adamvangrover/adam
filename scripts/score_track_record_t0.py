#!/usr/bin/env python3
"""Score the v30.next-T0 baseline epoch (runs outside h_ver).

Separate from ``scripts/score_track_record.py``, which reads the live ``TrackRecordLedger`` format.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64
SCORABLE_TYPES = {"binary_prob", "continuous_dist"}
SKIP_TYPES = {"pre_baseline_gap", "directional_only"}


def safe_repo_path(repo_root: Path, rel_or_abs: str) -> Path:
    root_resolved = repo_root.resolve()
    candidate = Path(rel_or_abs)
    resolved = candidate.resolve() if candidate.is_absolute() else (root_resolved / candidate).resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes repo root: {rel_or_abs}")
    return resolved


def row_sha256(row: dict[str, Any]) -> str:
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"{path.name}:{idx}: expected JSON object")
        rows.append(obj)
    return rows


def verify_chain(rows: list[dict[str, Any]]) -> tuple[bool, str]:
    expected_prev = GENESIS_HASH
    for idx, row in enumerate(rows, start=1):
        actual_prev = row.get("prev_hash")
        if actual_prev != expected_prev:
            return False, (
                f"Hash-chain break at line {idx} ({row.get('record_id', 'UNKNOWN')}): "
                f"expected {expected_prev[:12]}..., got {str(actual_prev)[:12]}..."
            )
        expected_prev = row_sha256(row)
    return True, expected_prev


def load_settlements(source: Path) -> dict[str, float | int]:
    """Read JSON/JSONL settlements from a file or directory: record_id -> resolved_value."""
    settlements: dict[str, float | int] = {}
    if not source.exists():
        raise FileNotFoundError(f"settlements not found: {source}")
    for path in [source] if source.is_file() else sorted(p for p in source.iterdir() if p.is_file()):
        if path.suffix == ".jsonl":
            for rec in load_jsonl(path):
                rid = rec.get("record_id")
                val = rec.get("resolved_value")
                if isinstance(rid, str) and isinstance(val, (int, float, bool)):
                    settlements[rid] = float(val) if isinstance(val, bool) else val
        elif path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else payload.get("settlements", [])
            if isinstance(items, list):
                for rec in items:
                    if isinstance(rec, dict):
                        rid = rec.get("record_id")
                        val = rec.get("resolved_value")
                        if isinstance(rid, str) and isinstance(val, (int, float, bool)):
                            settlements[rid] = float(val) if isinstance(val, bool) else val
    return settlements


def brier_score(prob: float, outcome: float) -> float:
    return round((prob - outcome) ** 2, 6)


def quantile_pinball_crps(quantiles: dict[str, float], outcome: float) -> float:
    """Approximate CRPS as 2x mean pinball loss across declared quantile levels."""
    pairs = sorted((float(k), float(v)) for k, v in quantiles.items())
    if not pairs:
        raise ValueError("Empty quantiles dict")
    total = 0.0
    for tau, q_val in pairs:
        err = outcome - q_val
        total += tau * err if err >= 0 else (tau - 1.0) * err
    return round(2.0 * total / len(pairs), 6)


def score_rows(
    rows: list[dict[str, Any]],
    settlements: dict[str, float | int],
) -> dict[str, Any]:
    brier_items: list[dict[str, Any]] = []
    crps_items: list[dict[str, Any]] = []
    pending_scorable: list[str] = []
    skipped_gap = 0
    skipped_directional = 0

    for row in rows:
        rid = str(row.get("record_id", ""))
        ftype = str(row.get("forecast_type", ""))
        if ftype == "pre_baseline_gap":
            skipped_gap += 1
            continue
        if ftype == "directional_only":
            skipped_directional += 1
            continue
        if ftype not in SCORABLE_TYPES:
            raise ValueError(f"Unsupported forecast_type '{ftype}' in {rid}")

        resolved = row.get("resolved_value")
        if resolved is None and rid in settlements:
            resolved = settlements[rid]

        if resolved is None:
            pending_scorable.append(rid)
            continue

        if ftype == "binary_prob":
            prob = row.get("predicted_prob")
            if prob is None:
                raise ValueError(f"Missing predicted_prob in {rid}")
            outcome = float(resolved)
            if outcome not in (0.0, 1.0):
                raise ValueError(f"Binary outcome must be 0 or 1 in {rid}, got {resolved}")
            brier_items.append({
                "record_id": rid,
                "instrument": row.get("instrument"),
                "predicted_prob": float(prob),
                "resolved_value": outcome,
                "brier_score": brier_score(float(prob), outcome),
            })
        elif ftype == "continuous_dist":
            quantiles = row.get("quantiles")
            if not isinstance(quantiles, dict) or not quantiles:
                raise ValueError(f"Missing quantiles in {rid}")
            outcome = float(resolved)
            crps_items.append({
                "record_id": rid,
                "instrument": row.get("instrument"),
                "resolved_value": outcome,
                "crps_score": quantile_pinball_crps(quantiles, outcome),
            })

    mean_brier = (
        round(sum(x["brier_score"] for x in brier_items) / len(brier_items), 6)
        if brier_items else None
    )
    mean_crps = (
        round(sum(x["crps_score"] for x in crps_items) / len(crps_items), 6)
        if crps_items else None
    )
    return {
        "total_rows": len(rows),
        "binary_scored": len(brier_items),
        "continuous_scored": len(crps_items),
        "pending_scorable": pending_scorable,
        "skipped_pre_baseline_gap": skipped_gap,
        "skipped_directional_only": skipped_directional,
        "mean_brier": mean_brier,
        "mean_crps": mean_crps,
        "binary_details": brier_items,
        "continuous_details": crps_items,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ADAM Post-Close Calibration Report",
        "",
        f"- Chain integrity: **{'PASS' if report['chain_valid'] else 'FAIL'}** (`{report['chain_tip'][:16]}...`)",
        f"- Total rows: **{report['total_rows']}** | Binary scored: **{report['binary_scored']}** | Continuous scored: **{report['continuous_scored']}**",
        f"- Excluded denominators: `{report['skipped_pre_baseline_gap']}` `pre_baseline_gap`, `{report['skipped_directional_only']}` `directional_only`",
        f"- Pending scorable: **{len(report['pending_scorable'])}**",
        f"- Mean Brier: **{report['mean_brier'] if report['mean_brier'] is not None else 'N/A'}** | Mean CRPS: **{report['mean_crps'] if report['mean_crps'] is not None else 'N/A'}**",
    ]
    if report["pending_scorable"]:
        lines += ["", "## Pending Settlement", ""]
        lines.extend(f"- `{rid}`" for rid in report["pending_scorable"])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Post-close SYSCORE track-record scorer")
    parser.add_argument("--repo-root", default=".", help="Repository root boundary")
    parser.add_argument("--track-record", default="state/track_record_t0.jsonl")
    parser.add_argument("--settlements", default="state/settlements_t0.json", help="Settlement file or directory")
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    parser.add_argument("--output", default="", help="Optional output file inside repo root")
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    tr_path = safe_repo_path(repo_root, args.track_record)
    settlements_path = safe_repo_path(repo_root, args.settlements)
    out_path = safe_repo_path(repo_root, args.output) if args.output else None
    if out_path and (out_path == tr_path or out_path.is_relative_to(settlements_path)):
        parser.error("--output must not overwrite the ledger or a settlement input")
    rows = load_jsonl(tr_path)
    ok, tip_or_err = verify_chain(rows)
    if not ok:
        print(f"ERROR: {tip_or_err}", file=sys.stderr)
        return 2

    settlements = load_settlements(settlements_path)
    metrics = score_rows(rows, settlements)
    report = {"chain_valid": True, "chain_tip": tip_or_err, **metrics}

    rendered = (
        json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.format == "json"
        else render_markdown(report)
    )
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
