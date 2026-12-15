"""Deterministic arbitration evaluation wired through ``src.adam.core.adapters.local.JsonLogicKernel``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

from pydantic import BaseModel, Field

from src.adam.core.adapters.local import JsonLogicKernel

ArbitrationDecision = Literal["HARD_ABORT", "ESCALATE_HITL", "REPAIR_TO_H_CTX", "COMMIT_AUTO"]
VALID_DECISIONS = frozenset({"HARD_ABORT", "ESCALATE_HITL", "REPAIR_TO_H_CTX", "COMMIT_AUTO"})

ARBITRATION_RULESET_PATH = (
    Path(__file__).resolve().parents[3] / "assets" / "rules" / "arbitration_decision_v30.1.2.json"
)


class ArbitrationInputs(BaseModel):
    sentinel_alert: bool = False
    layer0_status: str = "PASS"
    min_dag_confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    impact_level: str = "LOW"
    lme_classification_split: bool = False
    pd_divergence_bps: float = Field(default=0.0, ge=0.0)
    pd_divergence_theta_bps: float = Field(default=50.0, ge=0.0)
    rating_notch_delta: int = Field(default=0, ge=0)
    narrow_headroom: bool = False
    extraction_mismatch: bool = False
    repair_cycle_count: int = Field(default=0, ge=0)
    headroom_delta_breach: bool = False


class ArbitrationResult(BaseModel):
    decision: ArbitrationDecision
    jsonlogic_version: str
    ruleset_sha256: str
    inputs: dict[str, Any]


def load_arbitration_ruleset(path: Path = ARBITRATION_RULESET_PATH) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict) or not doc.get("jsonLogic_version"):
        raise ValueError(f"Invalid arbitration ruleset at {path}")
    return doc, digest


def evaluate_arbitration(
    inputs: ArbitrationInputs | Mapping[str, Any],
    *,
    kernel: Optional[Any] = None,
    ruleset_path: Path = ARBITRATION_RULESET_PATH,
) -> ArbitrationResult:
    """Evaluate the 5-rule arbitration chain via ``JsonLogicKernel`` with zero LLM override."""
    ruleset, digest = load_arbitration_ruleset(ruleset_path)
    payload = inputs.model_dump() if isinstance(inputs, ArbitrationInputs) else dict(inputs)
    eval_kernel = kernel if kernel is not None else JsonLogicKernel()
    decision = eval_kernel.evaluate(ruleset, "arbitration_decision", payload)
    if decision not in VALID_DECISIONS:
        decision = "HARD_ABORT"
    return ArbitrationResult(
        decision=decision,
        jsonlogic_version=str(ruleset["jsonLogic_version"]),
        ruleset_sha256=digest,
        inputs=payload,
    )
