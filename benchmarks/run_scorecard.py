#!/usr/bin/env python3
"""Run available ADAM benchmark probes and emit a canonical PROV-O scorecard."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path
from typing import Any

ITERATIONS = 1000


def canonical_sha256(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def collect_metrics() -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    try:
        extension = importlib.import_module("rust_ext")
        gatekeeper_type = extension.RustPDILGatekeeper
    except (ImportError, AttributeError):
        metrics.append({
            "name": "rust_pdil_pricing_latency_ms", "target": "<5.0 ms", "status": "PENDING",
            "reason": "Compiled rust_ext.RustPDILGatekeeper is unavailable in this checkout.",
        })
    else:
        gatekeeper = gatekeeper_type()
        payload = b'{"scorecard":"probe"}'
        start = time.perf_counter()
        for _ in range(ITERATIONS):
            gatekeeper.evaluate_gate(payload, 0.9, 0.5, 1.5, False, 4.5)
        latency_ms = (time.perf_counter() - start) * 1000 / ITERATIONS
        metrics.append({
            "name": "rust_pdil_pricing_latency_ms", "target": "<5.0 ms",
            "value": round(latency_ms, 6), "unit": "ms",
            "status": "PASS" if latency_ms < 5.0 else "FAIL", "iterations": ITERATIONS,
        })

    metrics.extend([
        {
            "name": "financebench_deterministic_accuracy", "target": ">=99.0%", "status": "PENDING",
            "reason": "No deterministic FinanceBench runner is available; the legacy evals/run_v23.5.py fabricates scores.",
        },
        {
            "name": "covenant_drift_percent", "target": "0.0%", "status": "PENDING",
            "reason": "Covenant drift evaluator is unavailable in this checkout.",
        },
    ])
    return metrics


def make_scorecard() -> dict[str, Any]:
    scorecard: dict[str, Any] = {
        "@context": "http://www.w3.org/ns/prov#",
        "@type": "prov:Entity",
        "prov:wasGeneratedBy": {
            "@type": "prov:Activity",
            "prov:wasAssociatedWith": "ADAM reproducible benchmark scorecard",
        },
        "metrics": collect_metrics(),
    }
    scorecard["prov:sha256"] = canonical_sha256(scorecard)
    return scorecard


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write the scorecard JSON to this path")
    args = parser.parse_args()
    scorecard = make_scorecard()
    rendered = json.dumps(scorecard, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return int(any(metric["status"] == "FAIL" for metric in scorecard["metrics"]))


if __name__ == "__main__":
    raise SystemExit(main())
