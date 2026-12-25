"""Brier score, Brier Skill Score, Murphy decomposition, and ensemble CRPS/CRPSS."""

from __future__ import annotations

import math
from typing import Sequence


def _validate_prob(p: float) -> float:
    if isinstance(p, bool) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError(f"probability must be finite in [0, 1], got {p!r}")
    return float(p)


def _validate_binary(y: float) -> float:
    if isinstance(y, bool) or not math.isfinite(y) or float(y) not in (0.0, 1.0):
        raise ValueError(f"binary outcome must be 0 or 1, got {y!r}")
    return float(y)


def _validate_finite(x: float, label: str) -> float:
    if isinstance(x, bool) or not math.isfinite(x):
        raise ValueError(f"{label} must be finite, got {x!r}")
    return float(x)


def brier_score(p: float, outcome: float) -> float:
    """Squared error (p - y)^2 for a single binary probability forecast."""
    return (_validate_prob(p) - _validate_binary(outcome)) ** 2


def mean_brier(probs: Sequence[float], outcomes: Sequence[float]) -> float:
    """Mean Brier score across paired probabilities and binary outcomes."""
    if len(probs) != len(outcomes) or not probs:
        raise ValueError("probs and outcomes must be non-empty sequences of equal length")
    return sum(brier_score(p, y) for p, y in zip(probs, outcomes)) / len(probs)


def brier_skill_score(
    probs: Sequence[float],
    outcomes: Sequence[float],
    base_rate: float | None = None,
) -> float:
    """Brier Skill Score: 1 - BS / BS_ref. Positive beats climatological base rate."""
    bs = mean_brier(probs, outcomes)
    ys = [_validate_binary(y) for y in outcomes]
    ref_p = sum(ys) / len(ys) if base_rate is None else _validate_prob(base_rate)
    bs_ref = sum((ref_p - y) ** 2 for y in ys) / len(ys)
    if bs_ref == 0.0:
        return 0.0 if bs == 0.0 else -math.inf
    return 1.0 - (bs / bs_ref)


def brier_decomposition(
    probs: Sequence[float],
    outcomes: Sequence[float],
    n_bins: int = 10,
) -> dict[str, float]:
    """Murphy (1973) decomposition: Brier = reliability - resolution + uncertainty."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if len(probs) != len(outcomes) or not probs:
        raise ValueError("probs and outcomes must be non-empty sequences of equal length")
    ps = [_validate_prob(p) for p in probs]
    ys = [_validate_binary(y) for y in outcomes]
    n = len(ps)
    o_bar = sum(ys) / n
    uncertainty = o_bar * (1.0 - o_bar)

    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, y in zip(ps, ys):
        idx = min(int(p * n_bins), n_bins - 1)
        bins[idx].append((p, y))

    reliability = 0.0
    resolution = 0.0
    for bucket in bins:
        if not bucket:
            continue
        k = len(bucket)
        f_k = sum(p for p, _ in bucket) / k
        o_k = sum(y for _, y in bucket) / k
        reliability += (k / n) * ((f_k - o_k) ** 2)
        resolution += (k / n) * ((o_k - o_bar) ** 2)

    return {
        "brier": sum((p - y) ** 2 for p, y in zip(ps, ys)) / n,
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
    }


def crps_ensemble(members: Sequence[float], outcome: float) -> float:
    """Exact ensemble CRPS: E|X - y| - 0.5 E|X - X'| (Gneiting & Raftery 2007, eq. 20)."""
    if not members:
        raise ValueError("ensemble must be non-empty")
    xs = sorted(_validate_finite(m, "ensemble member") for m in members)
    y = _validate_finite(outcome, "outcome")
    n = len(xs)
    term1 = sum(abs(x - y) for x in xs) / n
    # O(n log n) exact pairwise spread using sorted order statistics
    weighted_sum = sum((2 * i - n + 1) * x for i, x in enumerate(xs))
    term2 = weighted_sum / (n * n)
    return term1 - term2


def crps_skill_score(
    ensembles: Sequence[Sequence[float]],
    outcomes: Sequence[float],
    climatology_ensemble: Sequence[float] | None = None,
) -> float:
    """Continuous Ranked Probability Skill Score: 1 - mean(CRPS) / mean(CRPS_ref)."""
    if len(ensembles) != len(outcomes) or not ensembles:
        raise ValueError("ensembles and outcomes must be non-empty sequences of equal length")
    ys = [_validate_finite(y, "outcome") for y in outcomes]
    ref = list(climatology_ensemble) if climatology_ensemble is not None else ys
    if not ref:
        raise ValueError("climatology_ensemble must be non-empty")
    mean_crps = sum(crps_ensemble(e, y) for e, y in zip(ensembles, ys)) / len(ys)
    mean_ref = sum(crps_ensemble(ref, y) for y in ys) / len(ys)
    if mean_ref == 0.0:
        return 0.0 if mean_crps == 0.0 else -math.inf
    return 1.0 - (mean_crps / mean_ref)
