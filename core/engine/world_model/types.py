"""Data contracts and fidelity tiers for AdamWorldModel."""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Fidelity(str, Enum):
    """Simulation fidelity tiers ordered from deterministic fast path to full neuro-symbolic swarm."""

    L0_DETERMINISTIC = "L0_DETERMINISTIC"
    L1_PFN = "L1_PFN"
    L2_SWARM = "L2_SWARM"
    L3_FULL = "L3_FULL"


DEGRADATION_CHAIN: Dict[Fidelity, List[Fidelity]] = {
    Fidelity.L3_FULL: [Fidelity.L3_FULL, Fidelity.L2_SWARM, Fidelity.L0_DETERMINISTIC],
    Fidelity.L2_SWARM: [Fidelity.L2_SWARM, Fidelity.L0_DETERMINISTIC],
    Fidelity.L1_PFN: [Fidelity.L1_PFN, Fidelity.L0_DETERMINISTIC],
    Fidelity.L0_DETERMINISTIC: [Fidelity.L0_DETERMINISTIC],
}

UNCALIBRATED_LABEL = "[UNCALIBRATED]"
CALIBRATED_LABEL = "[CALIBRATED]"


class SimulationBudget(BaseModel):
    """Resource and execution budget for a world-model simulation call."""

    agent_count: int = Field(default=10, ge=1)
    max_cycles: int = Field(default=5, ge=1)
    max_steps: Optional[int] = Field(default=None, ge=1)
    max_latency_ms: Optional[int] = Field(default=None, ge=1)
    max_tokens: Optional[int] = Field(default=None, ge=0)
    timeout_seconds: Optional[float] = Field(default=None, gt=0.0)
    mock_mode: bool = Field(default=False)
    allow_mock_fallback: bool = Field(default=True)

    @property
    def cycles(self) -> int:
        """Alias for ``max_cycles`` for callers expecting a ``cycles`` attribute."""
        return self.max_cycles


class SimulationResult(BaseModel):
    """Standardized output returned by AdamWorldModel.simulate()."""

    fidelity: Fidelity
    requested_fidelity: Fidelity
    depth: int = Field(..., ge=1)
    prediction: Any
    confidence: float = Field(..., ge=0.0, le=1.0)
    calibrated: bool = False
    confidence_label: str = UNCALIBRATED_LABEL
    degraded: bool = False
    degradation_path: List[str] = Field(default_factory=list)
    state_hash: str
    ts_recv: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def degraded_from(self) -> Optional[Fidelity]:
        """Original requested fidelity when graceful degradation occurred, else None."""
        return self.requested_fidelity if self.degraded else None

    def downstream_metadata(self) -> Dict[str, Any]:
        """Required metadata envelope for downstream consumers (EXPERIENCE.md Section 2)."""
        return {
            "fidelity": self.fidelity.value,
            "depth": self.depth,
            "confidence": self.confidence,
            "calibrated": self.calibrated,
            "confidence_label": self.confidence_label,
        }

    def to_downstream_payload(self) -> Dict[str, Any]:
        """Full downstream payload carrying prediction alongside required calibration metadata."""
        return {
            "fidelity": self.fidelity.value,
            "depth": self.depth,
            "confidence": self.confidence,
            "confidence_label": self.confidence_label,
            "calibrated": self.calibrated,
            "state_hash": self.state_hash,
            "degraded_from": self.degraded_from.value if self.degraded_from else None,
            "prediction": self.prediction,
            "metadata": self.metadata,
        }


class PredictionRecord(BaseModel):
    """Append-only training/calibration record written to logs/world_model_predictions.jsonl."""

    ts_recv: str
    state_hash: str
    fidelity: str
    depth: int
    prediction: Any
    confidence: float = Field(..., ge=0.0, le=1.0)
    raw_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    calibrated: bool = False
    mock_mode: bool = False
    confidence_label: str = UNCALIBRATED_LABEL
    target: Optional[str] = None
    catalyst_id: Optional[str] = None
    snapshot_id: Optional[str] = None
