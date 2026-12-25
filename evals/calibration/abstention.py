"""Selective prediction and abstention calibration metrics."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence


def abstention_metrics(
    predictions: Sequence[Optional[float]],
    outcomes: Sequence[float],
    base_rate: float | None = None,
) -> dict[str, Any]:
    """Evaluate selective prediction where ``None`` marks an abstained forecast.

    Computes coverage, abstention rate, selective Brier on answered cases,
    always-predict Brier (filling abstentions with ``base_rate``), abstention gain,
    and Area Under the Risk-Coverage curve (AURC) ranked by decisiveness ``|p - 0.5|``.
    """
    if len(predictions) != len(outcomes) or not predictions:
        raise ValueError("predictions and outcomes must be non-empty sequences of equal length")

    ys: list[float] = []
    for y in outcomes:
        if isinstance(y, bool) or not math.isfinite(y) or float(y) not in (0.0, 1.0):
            raise ValueError(f"binary outcome must be 0 or 1, got {y!r}")
        ys.append(float(y))

    ref = sum(ys) / len(ys) if base_rate is None else float(base_rate)
    if not (0.0 <= ref <= 1.0):
        raise ValueError(f"base_rate must be in [0, 1], got {ref!r}")

    answered_pairs: list[tuple[float, float]] = []
    filled_brier_sum = 0.0
    for pred, y in zip(predictions, ys):
        if pred is None:
            filled_brier_sum += (ref - y) ** 2
            continue
        if isinstance(pred, bool) or not math.isfinite(pred) or not (0.0 <= pred <= 1.0):
            raise ValueError(f"prediction must be None or finite in [0, 1], got {pred!r}")
        p = float(pred)
        answered_pairs.append((p, y))
        filled_brier_sum += (p - y) ** 2

    total = len(predictions)
    answered = len(answered_pairs)
    abstained = total - answered
    coverage = answered / total
    always_brier = filled_brier_sum / total

    if answered == 0:
        return {
            "total": total,
            "answered": 0,
            "abstained": abstained,
            "coverage": 0.0,
            "abstention_rate": 1.0,
            "selective_brier": None,
            "always_predict_brier": round(always_brier, 6),
            "abstention_gain": 0.0,
            "aurc": None,
        }

    selective_brier = sum((p - y) ** 2 for p, y in answered_pairs) / answered
    # Rank answered forecasts by decisiveness |p - 0.5| descending for AURC
    ranked = sorted(answered_pairs, key=lambda pair: abs(pair[0] - 0.5), reverse=True)
    cum_loss = 0.0
    risk_sum = 0.0
    for idx, (p, y) in enumerate(ranked, start=1):
        cum_loss += (p - y) ** 2
        risk_sum += cum_loss / idx
    aurc = risk_sum / answered

    return {
        "total": total,
        "answered": answered,
        "abstained": abstained,
        "coverage": round(coverage, 6),
        "abstention_rate": round(abstained / total, 6),
        "selective_brier": round(selective_brier, 6),
        "always_predict_brier": round(always_brier, 6),
        "abstention_gain": round(always_brier - selective_brier, 6),
        "aurc": round(aurc, 6),
    }
