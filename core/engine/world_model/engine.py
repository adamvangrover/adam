"""AdamWorldModel unified multi-fidelity simulation facade."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.engine.world_model.adapters import (
    FidelityAdapter,
    L0DeterministicAdapter,
    L1PFNAdapter,
    L2SwarmAdapter,
    L3FullAdapter,
)
from core.engine.world_model.calibration import (
    CalibratedConfidenceScorer,
    CalibrationModel,
)
from core.engine.world_model.types import (
    CALIBRATED_LABEL,
    DEGRADATION_CHAIN,
    UNCALIBRATED_LABEL,
    Fidelity,
    PredictionRecord,
    SimulationBudget,
    SimulationResult,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PREDICTIONS_LOG = REPO_ROOT / "logs" / "world_model_predictions.jsonl"


def compute_state_hash(state: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash over serializable fields of state."""
    sanitized = {k: v for k, v in state.items() if not str(k).startswith("_")}
    canonical = json.dumps(sanitized, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AdamWorldModel:
    """
    Unified multi-fidelity world model facade.

    Exposes ``simulate(state, depth, fidelity, budget)`` across four fidelity tiers:
    - ``L0_DETERMINISTIC``: CrisisSimulationEngine
    - ``L1_PFN``: OSWMInference (Prior-Fitted Network)
    - ``L2_SWARM``: MiroFishSwarmEngine (parameterized personas & cycles)
    - ``L3_FULL``: MiroFishSwarmEngine + dynamic core agents + neuro-symbolic validation

    Supports graceful degradation (L3 -> L2 -> L0, L1 -> L0) and appends a
    prediction record to ``logs/world_model_predictions.jsonl`` on every call.
    """

    def __init__(
        self,
        adapters: Optional[Dict[Fidelity, FidelityAdapter]] = None,
        predictions_log: Path | str = DEFAULT_PREDICTIONS_LOG,
        emit_predictions: bool = True,
        mock_mode: bool = False,
        calibrator: Optional[CalibrationModel | CalibratedConfidenceScorer | Path | str] = None,
    ):
        default_adapters: Dict[Fidelity, FidelityAdapter] = {
            Fidelity.L0_DETERMINISTIC: L0DeterministicAdapter(),
            Fidelity.L1_PFN: L1PFNAdapter(),
            Fidelity.L2_SWARM: L2SwarmAdapter(),
            Fidelity.L3_FULL: L3FullAdapter(),
        }
        if adapters:
            default_adapters.update(adapters)
        self.adapters: Dict[Fidelity, FidelityAdapter] = default_adapters
        self.predictions_log = Path(predictions_log)
        self.emit_predictions = emit_predictions
        self.mock_mode = mock_mode
        self.calibrator: Optional[CalibratedConfidenceScorer] = self._coerce_calibrator(calibrator)

    @staticmethod
    def _coerce_calibrator(
        calibrator: Optional[CalibrationModel | CalibratedConfidenceScorer | Path | str],
    ) -> Optional[CalibratedConfidenceScorer]:
        if calibrator is None:
            return None
        if isinstance(calibrator, CalibratedConfidenceScorer):
            return calibrator
        if isinstance(calibrator, CalibrationModel):
            return CalibratedConfidenceScorer(model=calibrator)
        return CalibratedConfidenceScorer.from_path_or_passthrough(calibrator)

    @staticmethod
    def _coerce_fidelity(fidelity: Fidelity | str) -> Fidelity:
        if isinstance(fidelity, Fidelity):
            return fidelity
        return Fidelity(str(fidelity))

    def _coerce_budget(self, budget: Optional[SimulationBudget | Dict[str, Any]]) -> SimulationBudget:
        if budget is None:
            return SimulationBudget(mock_mode=self.mock_mode)
        if isinstance(budget, SimulationBudget):
            if self.mock_mode and not budget.mock_mode:
                return budget.model_copy(update={"mock_mode": True})
            return budget
        merged = dict(budget)
        if self.mock_mode:
            merged.setdefault("mock_mode", True)
        return SimulationBudget(**merged)

    def _append_prediction_record(self, result: SimulationResult, state: Dict[str, Any]) -> None:
        if not self.emit_predictions:
            return
        record = PredictionRecord(
            ts_recv=result.ts_recv,
            state_hash=result.state_hash,
            fidelity=result.fidelity.value,
            depth=result.depth,
            prediction=result.prediction,
            confidence=result.confidence,
            raw_confidence=float(result.metadata.get("raw_confidence", result.confidence)),
            calibrated=result.calibrated,
            mock_mode=bool(result.metadata.get("mock_mode", False)),
            confidence_label=result.confidence_label,
            target=str(state.get("target")) if state.get("target") is not None else None,
            catalyst_id=str(state.get("catalyst_id")) if state.get("catalyst_id") is not None else None,
            snapshot_id=str(state.get("snapshot_id")) if state.get("snapshot_id") is not None else None,
        )
        self.predictions_log.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.model_dump(), sort_keys=True, default=str)
        with self.predictions_log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    async def simulate(
        self,
        state: Dict[str, Any],
        depth: int = 1,
        fidelity: Fidelity | str = Fidelity.L0_DETERMINISTIC,
        budget: Optional[SimulationBudget | Dict[str, Any]] = None,
        allow_degradation: bool = True,
    ) -> SimulationResult:
        """Run a simulation at the requested fidelity tier with optional graceful degradation."""
        requested = self._coerce_fidelity(fidelity)
        sim_budget = self._coerce_budget(budget)
        state_hash = compute_state_hash(state)
        ts_recv = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        chain = DEGRADATION_CHAIN[requested] if allow_degradation else [requested]
        attempted: List[str] = []
        errors: Dict[str, str] = {}

        for tier in chain:
            attempted.append(tier.value)
            adapter = self.adapters.get(tier)
            if adapter is None:
                errors[tier.value] = f"No adapter registered for {tier.value}"
                continue
            try:
                prediction, raw_confidence, extra_meta = await adapter.run(state, depth, sim_budget)
                raw_conf_clamped = max(0.0, min(1.0, float(raw_confidence)))
                calibrated = bool(extra_meta.get("calibrated", False))
                final_confidence = raw_conf_clamped

                if self.calibrator is not None and not calibrated:
                    cal_conf, cal_flag = self.calibrator.calibrate_value(raw_conf_clamped, fidelity=tier.value)
                    if cal_flag:
                        final_confidence = cal_conf
                        calibrated = True

                confidence_label = CALIBRATED_LABEL if calibrated else UNCALIBRATED_LABEL
                meta = {
                    **extra_meta,
                    "fidelity": tier.value,
                    "depth": depth,
                    "confidence": final_confidence,
                    "raw_confidence": raw_conf_clamped,
                    "calibrated": calibrated,
                    "mock_mode": bool(extra_meta.get("mock_mode") or sim_budget.mock_mode),
                    "confidence_label": confidence_label,
                }
                if errors:
                    meta["degradation_errors"] = errors

                result = SimulationResult(
                    fidelity=tier,
                    requested_fidelity=requested,
                    depth=depth,
                    prediction=prediction,
                    confidence=final_confidence,
                    calibrated=calibrated,
                    confidence_label=confidence_label,
                    degraded=(tier != requested),
                    degradation_path=attempted,
                    state_hash=state_hash,
                    ts_recv=ts_recv,
                    metadata=meta,
                )
                self._append_prediction_record(result, state)
                return result
            except Exception as exc:
                logger.warning("WorldModel tier %s failed (%s); attempting fallback.", tier.value, exc)
                errors[tier.value] = str(exc)

        raise RuntimeError(f"All simulation fidelity tiers failed for {requested.value}: {errors}")
