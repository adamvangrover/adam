"""Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and reliability bins."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, Sequence


@dataclass(frozen=True)
class ReliabilityBin:
    bin_index: int
    lower: float
    upper: float
    count: int
    mean_pred: float
    empirical_rate: float
    gap: float


def _check_inputs(probs: Sequence[float], outcomes: Sequence[float]) -> tuple[list[float], list[float]]:
    if len(probs) != len(outcomes) or not probs:
        raise ValueError("probs and outcomes must be non-empty sequences of equal length")
    ps: list[float] = []
    ys: list[float] = []
    for p, y in zip(probs, outcomes):
        if isinstance(p, bool) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
            raise ValueError(f"probability must be finite in [0, 1], got {p!r}")
        if isinstance(y, bool) or not math.isfinite(y) or float(y) not in (0.0, 1.0):
            raise ValueError(f"binary outcome must be 0 or 1, got {y!r}")
        ps.append(float(p))
        ys.append(float(y))
    return ps, ys


def expected_calibration_error(
    probs: Sequence[float],
    outcomes: Sequence[float],
    n_bins: int = 10,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> dict[str, Any]:
    """Compute ECE, MCE, and per-bin reliability diagram statistics."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    ps, ys = _check_inputs(probs, outcomes)
    n = len(ps)

    buckets: list[tuple[float, float, list[tuple[float, float]]]] = []
    if strategy == "uniform":
        raw: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
        for p, y in zip(ps, ys):
            idx = min(int(p * n_bins), n_bins - 1)
            raw[idx].append((p, y))
        for i, items in enumerate(raw):
            buckets.append((i / n_bins, (i + 1) / n_bins, items))
    elif strategy == "quantile":
        paired = sorted(zip(ps, ys), key=lambda pair: pair[0])
        for i in range(n_bins):
            start = (i * n) // n_bins
            end = ((i + 1) * n) // n_bins
            items = paired[start:end]
            lo = items[0][0] if items else 0.0
            hi = items[-1][0] if items else 0.0
            buckets.append((lo, hi, items))
    else:
        raise ValueError(f"unknown binning strategy: {strategy!r}")

    bins_out: list[ReliabilityBin] = []
    ece = 0.0
    mce = 0.0
    for idx, (lo, hi, items) in enumerate(buckets):
        if not items:
            continue
        k = len(items)
        mean_p = sum(p for p, _ in items) / k
        emp = sum(y for _, y in items) / k
        gap = abs(mean_p - emp)
        ece += (k / n) * gap
        if gap > mce:
            mce = gap
        bins_out.append(
            ReliabilityBin(
                bin_index=idx,
                lower=round(lo, 6),
                upper=round(hi, 6),
                count=k,
                mean_pred=round(mean_p, 6),
                empirical_rate=round(emp, 6),
                gap=round(gap, 6),
            )
        )

    return {
        "ece": round(ece, 6),
        "mce": round(mce, 6),
        "count": n,
        "strategy": strategy,
        "bins": [asdict(b) for b in bins_out],
    }
