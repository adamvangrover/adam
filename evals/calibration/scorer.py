"""Aggregate out-of-sample scoring across paired forecast and outcome records."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Optional, Sequence

from evals.calibration.abstention import abstention_metrics
from evals.calibration.brier import (
    brier_decomposition,
    brier_score,
    brier_skill_score,
    crps_ensemble,
    crps_skill_score,
    mean_brier,
)
from evals.calibration.distribution_shift import (
    page_hinkley_drift,
    population_stability_index,
    rolling_score_drift,
)
from evals.calibration.ece import expected_calibration_error


def score_resolved_pairs(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    """Compute binary/continuous calibration metrics, drift alarms, and ranked misses."""
    bin_probs: list[float] = []
    bin_outcomes: list[float] = []
    bin_selective: list[Optional[float]] = []
    bin_all_outcomes: list[float] = []
    bin_errors: list[float] = []
    cont_by_target: dict[str, tuple[list[list[float]], list[float], list[float]]] = defaultdict(
        lambda: ([], [], [])
    )
    misses: list[dict[str, Any]] = []

    for fc, out in pairs:
        y = float(out["realized_value"])
        if fc["kind"] == "binary":
            bin_all_outcomes.append(y)
            if fc["abstained"]:
                bin_selective.append(None)
                continue
            p = float(fc["probability"])
            err = brier_score(p, y)
            bin_probs.append(p)
            bin_outcomes.append(y)
            bin_selective.append(p)
            bin_errors.append(err)
            misses.append({
                "forecast_id": fc["forecast_id"],
                "agent_id": fc["agent_id"],
                "instrument": fc["instrument"],
                "target": fc["target"],
                "kind": "binary",
                "metric": "brier",
                "error": round(err, 6),
                "predicted": p,
                "realized": y,
                "resolution_date": fc["resolution_date"],
            })
        elif not fc["abstained"]:
            ens = [float(x) for x in fc["ensemble"]]
            err = crps_ensemble(ens, y)
            cont_by_target[fc["target"]][0].append(ens)
            cont_by_target[fc["target"]][1].append(y)
            cont_by_target[fc["target"]][2].append(err)
            misses.append({
                "forecast_id": fc["forecast_id"],
                "agent_id": fc["agent_id"],
                "instrument": fc["instrument"],
                "target": fc["target"],
                "kind": "continuous",
                "metric": "crps",
                "error": round(err, 6),
                "predicted": round(sum(ens) / len(ens), 6),
                "realized": y,
                "resolution_date": fc["resolution_date"],
            })

    binary_summary: Optional[dict[str, Any]] = None
    if bin_probs:
        bss = brier_skill_score(bin_probs, bin_outcomes)
        decomp = brier_decomposition(bin_probs, bin_outcomes)
        ece = expected_calibration_error(bin_probs, bin_outcomes)
        psi = (
            population_stability_index(
                bin_probs[: len(bin_probs) // 2], bin_probs[len(bin_probs) // 2 :]
            )
            if len(bin_probs) >= 4
            else {"psi": None, "severity": "insufficient_data"}
        )
        binary_summary = {
            "count": len(bin_probs),
            "mean_brier": round(mean_brier(bin_probs, bin_outcomes), 6),
            "bss": round(bss, 6) if math.isfinite(bss) else None,
            "decomposition": {k: round(v, 6) for k, v in decomp.items()},
            "ece": ece["ece"],
            "mce": ece["mce"],
            "abstention": abstention_metrics(bin_selective, bin_all_outcomes),
            "drift_rolling": rolling_score_drift(bin_errors, baseline_window=5, recent_window=5),
            "drift_page_hinkley": page_hinkley_drift(bin_errors, min_samples=6),
            "psi": psi,
        }
    elif bin_all_outcomes:
        binary_summary = {
            "count": 0,
            "mean_brier": None,
            "bss": None,
            "decomposition": None,
            "ece": None,
            "mce": None,
            "abstention": abstention_metrics(bin_selective, bin_all_outcomes),
            "drift_rolling": {"drift_detected": False, "insufficient_data": True},
            "drift_page_hinkley": {"drift_detected": False, "samples": 0},
            "psi": {"psi": None, "severity": "insufficient_data"},
        }

    continuous_summary: dict[str, dict[str, Any]] = {}
    drifted_targets: list[str] = []
    for target, (ensembles, ys, errs) in sorted(cont_by_target.items()):
        crpss = crps_skill_score(ensembles, ys)
        mean_c = sum(errs) / len(ys)
        t_drift = page_hinkley_drift(errs, min_samples=6)
        if t_drift["drift_detected"]:
            drifted_targets.append(target)
        continuous_summary[target] = {
            "count": len(ys),
            "mean_crps": round(mean_c, 6),
            "crpss": round(crpss, 6) if math.isfinite(crpss) else None,
            "drift_page_hinkley": t_drift,
        }

    continuous_drift = (
        {"drift_detected": bool(drifted_targets), "drifted_targets": drifted_targets}
        if continuous_summary
        else None
    )

    misses.sort(key=lambda item: item["error"], reverse=True)
    return {
        "resolved_count": len(pairs),
        "binary": binary_summary,
        "continuous": continuous_summary,
        "continuous_drift": continuous_drift,
        "misses": misses,
    }
