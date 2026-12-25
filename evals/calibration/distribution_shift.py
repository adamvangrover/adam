"""Distribution shift, PSI, rolling score drift, and Page-Hinkley change-point detection."""

from __future__ import annotations

import math
from typing import Any, Sequence

_EPS = 1e-6


def _finite_list(values: Sequence[float], label: str) -> list[float]:
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{label} values must be finite, got {v!r}")
        out.append(float(v))
    return out


def population_stability_index(
    reference: Sequence[float],
    current: Sequence[float],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Population Stability Index (PSI) between reference and current distributions."""
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    ref = _finite_list(reference, "reference")
    cur = _finite_list(current, "current")
    if not ref or not cur:
        raise ValueError("reference and current must be non-empty")

    lo = min(min(ref), min(cur))
    hi = max(max(ref), max(cur))
    if hi == lo:
        return {"psi": 0.0, "severity": "ok", "n_bins": n_bins}

    width = (hi - lo) / n_bins
    ref_counts = [0] * n_bins
    cur_counts = [0] * n_bins
    for x in ref:
        idx = min(int((x - lo) / width), n_bins - 1)
        ref_counts[idx] += 1
    for x in cur:
        idx = min(int((x - lo) / width), n_bins - 1)
        cur_counts[idx] += 1

    psi = 0.0
    for r_c, c_c in zip(ref_counts, cur_counts):
        r_p = max(r_c / len(ref), _EPS)
        c_p = max(c_c / len(cur), _EPS)
        psi += (c_p - r_p) * math.log(c_p / r_p)

    severity = "ok" if psi < 0.10 else ("watch" if psi < 0.25 else "alert")
    return {"psi": round(psi, 6), "severity": severity, "n_bins": n_bins}


def rolling_score_drift(
    scores: Sequence[float],
    baseline_window: int = 20,
    recent_window: int = 10,
    threshold_sigma: float = 2.0,
) -> dict[str, Any]:
    """Detect upward drift in error scores (Brier or CRPS) vs. preceding baseline window."""
    xs = _finite_list(scores, "scores")
    needed = baseline_window + recent_window
    if len(xs) < needed:
        return {
            "drift_detected": False,
            "insufficient_data": True,
            "available": len(xs),
            "required": needed,
        }
    recent = xs[-recent_window:]
    baseline = xs[-(needed):-recent_window]
    base_mean = sum(baseline) / len(baseline)
    recent_mean = sum(recent) / len(recent)
    var = sum((x - base_mean) ** 2 for x in baseline) / len(baseline)
    std = math.sqrt(var)
    if std == 0.0:
        z_score = 0.0 if recent_mean <= base_mean else math.inf
    else:
        z_score = (recent_mean - base_mean) / (std / math.sqrt(len(recent)))

    return {
        "drift_detected": z_score >= threshold_sigma,
        "insufficient_data": False,
        "baseline_mean": round(base_mean, 6),
        "baseline_std": round(std, 6),
        "recent_mean": round(recent_mean, 6),
        "z_score": round(z_score, 6) if math.isfinite(z_score) else None,
        "threshold_sigma": threshold_sigma,
    }


def page_hinkley_drift(
    scores: Sequence[float],
    delta: float = 0.005,
    threshold: float = 0.15,
    min_samples: int = 10,
) -> dict[str, Any]:
    """One-sided Page-Hinkley test for sustained upward shift in forecast error."""
    xs = _finite_list(scores, "scores")
    if len(xs) < min_samples:
        return {
            "drift_detected": False,
            "change_index": None,
            "max_statistic": 0.0,
            "samples": len(xs),
        }
    running_mean = 0.0
    cum_sum = 0.0
    min_cum = 0.0
    max_stat = 0.0
    change_idx: int | None = None

    for idx, x in enumerate(xs, start=1):
        running_mean += (x - running_mean) / idx
        cum_sum += x - running_mean - delta
        if cum_sum < min_cum:
            min_cum = cum_sum
        stat = cum_sum - min_cum
        if stat > max_stat:
            max_stat = stat
        if idx >= min_samples and stat > threshold and change_idx is None:
            change_idx = idx - 1

    return {
        "drift_detected": change_idx is not None,
        "change_index": change_idx,
        "max_statistic": round(max_stat, 6),
        "samples": len(xs),
    }
