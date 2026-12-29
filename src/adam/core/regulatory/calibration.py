"""Deterministic confidence calibration (PAVA isotonic & Platt) and 99%+ triad evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


class IsotonicCalibrator:
    """Pure-Python Pool Adjacent Violators Algorithm (PAVA) isotonic regression calibrator.

    Maps raw model confidence scores in [0, 1] monotonically onto calibrated probabilities.
    """

    def __init__(self) -> None:
        self._xs: List[float] = []
        self._ys: List[float] = []

    def fit(self, raw_scores: Sequence[float], outcomes: Sequence[int]) -> "IsotonicCalibrator":
        if len(raw_scores) != len(outcomes) or not raw_scores:
            raise ValueError("raw_scores and outcomes must be non-empty and of equal length")

        grouped: Dict[float, List[float]] = {}
        for raw, out in zip(raw_scores, outcomes):
            key = float(raw)
            bucket = grouped.get(key)
            if bucket is None:
                grouped[key] = [float(out), 1.0]
            else:
                bucket[0] += float(out)
                bucket[1] += 1.0

        # Blocks: [sum_y, count, x_min, x_max]
        blocks: List[List[float]] = []
        for x in sorted(grouped):
            sum_y, count = grouped[x]
            blocks.append([sum_y, count, x, x])
            while len(blocks) >= 2:
                prev_mean = blocks[-2][0] / blocks[-2][1]
                curr_mean = blocks[-1][0] / blocks[-1][1]
                if prev_mean > curr_mean:
                    merged = [
                        blocks[-2][0] + blocks[-1][0],
                        blocks[-2][1] + blocks[-1][1],
                        blocks[-2][2],
                        blocks[-1][3],
                    ]
                    blocks.pop()
                    blocks[-1] = merged
                else:
                    break

        xs: List[float] = []
        ys: List[float] = []
        for sum_y, count, x_min, x_max in blocks:
            mean_y = max(0.0, min(1.0, sum_y / count))
            if not xs or x_min > xs[-1]:
                xs.append(x_min)
                ys.append(mean_y)
            if x_max > xs[-1]:
                xs.append(x_max)
                ys.append(mean_y)

        self._xs = xs
        self._ys = ys
        return self

    def predict(self, raw_score: float) -> float:
        if not self._xs:
            raise RuntimeError("IsotonicCalibrator must be fitted before predict()")
        x = float(raw_score)
        if x <= self._xs[0]:
            return self._ys[0]
        if x >= self._xs[-1]:
            return self._ys[-1]
        for idx in range(len(self._xs) - 1):
            x0, x1 = self._xs[idx], self._xs[idx + 1]
            if x0 <= x <= x1:
                if x1 == x0:
                    return self._ys[idx]
                t = (x - x0) / (x1 - x0)
                return self._ys[idx] + t * (self._ys[idx + 1] - self._ys[idx])
        return self._ys[-1]


class PlattCalibrator:
    """Logistic (Platt) scaling calibrator: sigmoid(a * logit(p) + b)."""

    def __init__(self, a: float = 1.0, b: float = 0.0) -> None:
        self.a = a
        self.b = b

    @staticmethod
    def _logit(p: float) -> float:
        clipped = max(1e-6, min(1.0 - 1e-6, float(p)))
        return math.log(clipped / (1.0 - clipped))

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            ez = math.exp(-z)
            return 1.0 / (1.0 + ez)
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def fit(
        self,
        raw_scores: Sequence[float],
        outcomes: Sequence[int],
        *,
        lr: float = 0.05,
        steps: int = 400,
    ) -> "PlattCalibrator":
        if len(raw_scores) != len(outcomes) or not raw_scores:
            raise ValueError("raw_scores and outcomes must be non-empty and of equal length")
        logits = [self._logit(p) for p in raw_scores]
        ys = [float(y) for y in outcomes]
        n = float(len(ys))
        a, b = self.a, self.b
        for _ in range(steps):
            grad_a = 0.0
            grad_b = 0.0
            for z, y in zip(logits, ys):
                pred = self._sigmoid(a * z + b)
                err = pred - y
                grad_a += err * z
                grad_b += err
            a -= lr * (grad_a / n)
            b -= lr * (grad_b / n)
        self.a, self.b = a, b
        return self

    def predict(self, raw_score: float) -> float:
        return self._sigmoid(self.a * self._logit(raw_score) + self.b)


def compute_ece(
    confidences: Sequence[float],
    outcomes: Sequence[int],
    *,
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    if len(confidences) != len(outcomes) or not confidences:
        raise ValueError("confidences and outcomes must be non-empty and of equal length")
    n = len(confidences)
    bins: List[List[Tuple[float, int]]] = [[] for _ in range(num_bins)]
    for conf, out in zip(confidences, outcomes):
        idx = min(num_bins - 1, max(0, int(conf * num_bins)))
        bins[idx].append((float(conf), int(out)))
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(o for _, o in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return round(ece, 6)


@dataclass
class TriadEvaluationSummary:
    total_cases: int
    auto_approve_count: int
    auto_approve_correct: int
    auto_approve_accuracy: float
    citation_faithfulness_rate: float
    otel_completeness_rate: float
    ece_raw: float
    ece_calibrated: float
    gate_distribution: Dict[str, int]
    deployment_gate_passed: bool
    gate_failures: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_cases": self.total_cases,
            "auto_approve_count": self.auto_approve_count,
            "auto_approve_correct": self.auto_approve_correct,
            "auto_approve_accuracy": round(self.auto_approve_accuracy, 6),
            "citation_faithfulness_rate": round(self.citation_faithfulness_rate, 6),
            "otel_completeness_rate": round(self.otel_completeness_rate, 6),
            "ece_raw": self.ece_raw,
            "ece_calibrated": self.ece_calibrated,
            "gate_distribution": self.gate_distribution,
            "deployment_gate_passed": self.deployment_gate_passed,
            "gate_failures": self.gate_failures,
        }
