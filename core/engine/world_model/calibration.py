"""Empirical confidence calibration model and pluggable CalibratedConfidenceScorer.

Fits histogram-bin calibration (per-fidelity with global fallback and Laplace smoothing)
from labeled prediction records produced by ``scripts/score_world_model.py``, and plugs
directly into ``MiroFishSwarmEngine``, ``AgentPersonaAdapter``, and ``AdamWorldModel``.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from core.engine.swarm.mirofish_engine import (
    ConfidenceScorer,
    PassthroughConfidenceScorer,
    ScoredOutcome,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CALIBRATION_ARTIFACT = REPO_ROOT / "logs" / "world_model_calibration.json"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _brier(pairs: Sequence[Tuple[float, int]]) -> Optional[float]:
    if not pairs:
        return None
    return round(sum((p - y) ** 2 for p, y in pairs) / len(pairs), 6)


def _ece(pairs: Sequence[Tuple[float, int]], num_bins: int = 10) -> Optional[float]:
    if not pairs:
        return None
    bins: List[List[Tuple[float, int]]] = [[] for _ in range(max(1, num_bins))]
    for p, y in pairs:
        idx = min(len(bins) - 1, int(_clamp01(p) * len(bins)))
        bins[idx].append((p, y))
    total = len(pairs)
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_p = sum(p for p, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(avg_y - avg_p)
    return round(ece, 6)


class CalibrationBin(BaseModel):
    """Single empirical calibration bin over [lower, upper]."""

    bin_index: int = Field(..., ge=0)
    lower: float = Field(..., ge=0.0, le=1.0)
    upper: float = Field(..., ge=0.0, le=1.0)
    count: int = Field(default=0, ge=0)
    mean_confidence: float = Field(..., ge=0.0, le=1.0)
    empirical_accuracy: float = Field(..., ge=0.0, le=1.0)


class CalibrationModel(BaseModel):
    """Versioned histogram-bin confidence calibration artifact."""

    schema_version: str = "world_model_calibration.v1"
    method: str = "histogram_binning_smoothed"
    fitted_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    num_bins: int = Field(default=10, ge=1)
    min_samples_for_calibration: int = Field(default=10, ge=1)
    smoothing_strength: float = Field(default=2.0, ge=0.0)
    sample_count: int = Field(default=0, ge=0)
    brier_before: Optional[float] = None
    brier_after: Optional[float] = None
    ece_before: Optional[float] = None
    ece_after: Optional[float] = None
    global_bins: List[CalibrationBin] = Field(default_factory=list)
    per_fidelity: Dict[str, List[CalibrationBin]] = Field(default_factory=dict)

    @property
    def is_fitted(self) -> bool:
        return self.sample_count >= self.min_samples_for_calibration and bool(self.global_bins)

    @staticmethod
    def _build_bins(
        pairs: Sequence[Tuple[float, int]],
        num_bins: int,
        smoothing_strength: float,
    ) -> List[CalibrationBin]:
        buckets: List[List[Tuple[float, int]]] = [[] for _ in range(num_bins)]
        for conf, outcome in pairs:
            c = _clamp01(conf)
            idx = min(num_bins - 1, int(c * num_bins))
            buckets[idx].append((c, int(outcome)))

        bins: List[CalibrationBin] = []
        for idx, bucket in enumerate(buckets):
            lower = round(idx / num_bins, 6)
            upper = round((idx + 1) / num_bins, 6)
            midpoint = (lower + upper) / 2.0
            n = len(bucket)
            if n == 0:
                mean_c = midpoint
                emp_acc = midpoint
            else:
                mean_c = sum(p for p, _ in bucket) / n
                positives = sum(y for _, y in bucket)
                # Shrink sparse bins gently toward mean_c so tiny bins do not overfit to 0.0 / 1.0
                emp_acc = (positives + smoothing_strength * mean_c) / (n + smoothing_strength)
            bins.append(
                CalibrationBin(
                    bin_index=idx,
                    lower=lower,
                    upper=upper,
                    count=n,
                    mean_confidence=round(_clamp01(mean_c), 6),
                    empirical_accuracy=round(_clamp01(emp_acc), 6),
                )
            )
        return bins

    @classmethod
    def fit(
        cls,
        labeled_records: Sequence[Dict[str, Any]],
        num_bins: int = 10,
        min_samples_for_calibration: int = 10,
        smoothing_strength: float = 2.0,
    ) -> "CalibrationModel":
        """Fit a calibration model from reconciled prediction records."""
        all_pairs: List[Tuple[float, int]] = []
        by_fidelity: Dict[str, List[Tuple[float, int]]] = defaultdict(list)

        for rec in labeled_records:
            if "outcome" not in rec:
                continue
            if rec.get("raw_confidence") is not None:
                raw_val = rec["raw_confidence"]
            elif rec.get("calibrated"):
                # Never refit on already-calibrated scores when raw_confidence is missing
                continue
            elif "confidence" in rec:
                raw_val = rec["confidence"]
            else:
                continue
            conf = _clamp01(float(raw_val))
            outcome = 1 if int(rec["outcome"]) >= 1 else 0
            fidelity = str(rec.get("fidelity") or "UNKNOWN")
            all_pairs.append((conf, outcome))
            by_fidelity[fidelity].append((conf, outcome))

        global_bins = cls._build_bins(all_pairs, num_bins, smoothing_strength) if all_pairs else []
        per_fidelity_bins: Dict[str, List[CalibrationBin]] = {}
        for fid, pairs in sorted(by_fidelity.items()):
            if len(pairs) >= min_samples_for_calibration:
                per_fidelity_bins[fid] = cls._build_bins(pairs, num_bins, smoothing_strength)

        model = cls(
            num_bins=num_bins,
            min_samples_for_calibration=min_samples_for_calibration,
            smoothing_strength=smoothing_strength,
            sample_count=len(all_pairs),
            brier_before=_brier(all_pairs),
            ece_before=_ece(all_pairs, num_bins=num_bins),
            global_bins=global_bins,
            per_fidelity=per_fidelity_bins,
        )

        if model.is_fitted:
            calibrated_pairs: List[Tuple[float, int]] = []
            for rec in labeled_records:
                if "outcome" not in rec:
                    continue
                if rec.get("raw_confidence") is not None:
                    raw_val = rec["raw_confidence"]
                elif rec.get("calibrated"):
                    continue
                elif "confidence" in rec:
                    raw_val = rec["confidence"]
                else:
                    continue
                cal_c, _ = model.calibrate(float(raw_val), fidelity=str(rec.get("fidelity") or ""))
                calibrated_pairs.append((cal_c, 1 if int(rec["outcome"]) >= 1 else 0))
            model.brier_after = _brier(calibrated_pairs)
            model.ece_after = _ece(calibrated_pairs, num_bins=num_bins)

        return model

    def calibrate(self, raw_confidence: float, fidelity: Optional[str] = None) -> Tuple[float, bool]:
        """Map a raw confidence score to ``(calibrated_confidence, is_calibrated)``."""
        clamped = _clamp01(raw_confidence)
        if not self.is_fitted:
            return clamped, False

        bins = self.per_fidelity.get(str(fidelity or "")) if fidelity else None
        idx = min(self.num_bins - 1, int(clamped * self.num_bins))

        if bins and idx < len(bins) and bins[idx].count > 0:
            return _clamp01(bins[idx].empirical_accuracy), True

        if idx < len(self.global_bins) and self.global_bins[idx].count > 0:
            return _clamp01(self.global_bins[idx].empirical_accuracy), True

        # Empty bin even globally: fall back to nearest populated global bin
        populated = [b for b in self.global_bins if b.count > 0]
        if not populated:
            return clamped, False
        nearest = min(populated, key=lambda b: abs(b.mean_confidence - clamped))
        return _clamp01(nearest.empirical_accuracy), True

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.model_dump(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> "CalibrationModel":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)


class CalibratedConfidenceScorer:
    """ConfidenceScorer that applies a fitted CalibrationModel over a base scorer.

    Safely degrades to uncalibrated passthrough when no fitted artifact is available.
    """

    def __init__(
        self,
        model: Optional[CalibrationModel] = None,
        base_scorer: Optional[ConfidenceScorer] = None,
        default_fidelity: Optional[str] = None,
    ):
        self.model = model
        self.base_scorer: ConfidenceScorer = base_scorer if base_scorer is not None else PassthroughConfidenceScorer()
        self.default_fidelity = default_fidelity

    @property
    def is_calibrated(self) -> bool:
        return bool(self.model is not None and self.model.is_fitted)

    @classmethod
    def from_path_or_passthrough(
        cls,
        artifact_path: Path | str = DEFAULT_CALIBRATION_ARTIFACT,
        base_scorer: Optional[ConfidenceScorer] = None,
        default_fidelity: Optional[str] = None,
    ) -> "CalibratedConfidenceScorer":
        path = Path(artifact_path)
        model: Optional[CalibrationModel] = None
        if path.is_file():
            try:
                model = CalibrationModel.load(path)
            except Exception as exc:
                logger.warning("Failed to load calibration artifact %s (%s); using uncalibrated passthrough.", path, exc)
        return cls(model=model, base_scorer=base_scorer, default_fidelity=default_fidelity)

    def calibrate_value(self, raw_confidence: float, fidelity: Optional[str] = None) -> Tuple[float, bool]:
        if self.model is None:
            return _clamp01(raw_confidence), False
        return self.model.calibrate(raw_confidence, fidelity=fidelity or self.default_fidelity)

    def score(self, raw_result: Any, context: Optional[Dict[str, Any]] = None) -> ScoredOutcome:
        base = self.base_scorer.score(raw_result, context)
        fidelity = None
        if isinstance(context, dict) and context.get("fidelity"):
            fidelity = str(context["fidelity"])
        calibrated_conf, is_cal = self.calibrate_value(base.confidence, fidelity=fidelity)
        return ScoredOutcome(
            sentiment=base.sentiment,
            confidence=calibrated_conf,
            calibrated=is_cal,
            rationale=base.rationale,
            action_type=base.action_type,
        )
