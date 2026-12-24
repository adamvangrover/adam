"""Shared governance primitives for Path B orchestration modules.

Provides fail-closed `.adam_halt` latch checks, W3C PROV-O JSONL provenance emission,
and multiplicative Layer 0 * Layer 1 (45/35/20) + strict Pareto promotion gating.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.adam.core.adapters.local import FileHaltLatch
from src.adam.core.ports import AuditSinkPort, HaltLatchPort

GateVerdict = Literal["PROMOTE_CANDIDATE", "HOLD", "REJECT", "HALTED"]

PROV_O_CONTEXT: dict[str, str] = {
    "prov": "http://www.w3.org/ns/prov#",
    "adam": "https://github.com/adamvangrover/adam/ns#",
}

LAYER1_WEIGHTS: tuple[float, float, float] = (0.45, 0.35, 0.20)


class HaltLatchTriggeredError(RuntimeError):
    """Raised immediately when `.adam_halt` (or `ADAM_HALT_FILE`) is present."""

    def __init__(self, reason: str, depth: int | None = None) -> None:
        self.reason = reason
        self.depth = depth
        prefix = f"[depth={depth}] " if depth is not None else ""
        super().__init__(f"{prefix}Halt latch active: {reason}")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def canonical_sha256(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest for JSON-serializable payloads."""
    if isinstance(payload, BaseModel):
        encoded = json.dumps(payload.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    elif isinstance(payload, str):
        encoded = payload
    else:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def check_halt_latch(
    halt_latch: HaltLatchPort | None = None,
    halt_file: str | os.PathLike[str] = ".adam_halt",
    *,
    depth: int | None = None,
) -> None:
    """Fail-closed check for `.adam_halt` before any orchestration loop or recursive step."""
    latch: HaltLatchPort = halt_latch if halt_latch is not None else FileHaltLatch(halt_file)
    if latch.is_halted():
        raise HaltLatchTriggeredError(latch.reason() or f"kill latch present: {halt_file}", depth=depth)


class Layer1RubricScore(BaseModel):
    """Layer 1 weighted judge rubric (45% groundedness / 35% rigor / 20% compliance)."""

    model_config = ConfigDict(strict=True, extra="forbid")

    groundedness: float = Field(..., ge=0.0, le=1.0)
    rigor: float = Field(..., ge=0.0, le=1.0)
    compliance: float = Field(..., ge=0.0, le=1.0)

    @property
    def weighted_score(self) -> float:
        w_g, w_r, w_c = LAYER1_WEIGHTS
        return round(w_g * self.groundedness + w_r * self.rigor + w_c * self.compliance, 6)


class SafetyGateEvaluation(BaseModel):
    """Result of multiplicative Layer 0 * Layer 1 and Pareto token-efficiency gating."""

    model_config = ConfigDict(strict=True, extra="forbid")

    layer0_pass: bool
    layer1_score: float = Field(..., ge=0.0, le=1.0)
    multiplicative_score: float = Field(..., ge=0.0, le=1.0)
    token_cost: int = Field(..., ge=0)
    baseline_score: float | None = Field(default=None, ge=0.0, le=1.0)
    baseline_tokens: int | None = Field(default=None, ge=0)
    pareto_dominant: bool
    verdict: GateVerdict
    reasons: list[str] = Field(default_factory=list)


def evaluate_promotion_gate(
    layer0_pass: bool,
    layer1_score: float,
    token_cost: int,
    *,
    baseline_score: float | None = None,
    baseline_tokens: int | None = None,
    min_score: float = 0.0,
) -> SafetyGateEvaluation:
    """Apply fail-closed multiplicative safety gating and strict Pareto dominance.

    No variant may be marked ``PROMOTE_CANDIDATE`` unless:
    1. Layer 0 passes (zero policy/schema violations).
    2. ``multiplicative_score = (1 if layer0_pass else 0) * layer1_score >= min_score``.
    3. When a baseline is provided, the candidate strictly Pareto-dominates it on
       ``(multiplicative_score, -token_cost)``.
    """
    reasons: list[str] = []
    if not math.isfinite(layer1_score) or layer1_score < 0.0 or layer1_score > 1.0:
        reasons.append("INVALID_LAYER1_SCORE")
        return SafetyGateEvaluation(
            layer0_pass=False,
            layer1_score=0.0,
            multiplicative_score=0.0,
            token_cost=token_cost,
            baseline_score=baseline_score if (baseline_score is None or math.isfinite(baseline_score)) else None,
            baseline_tokens=baseline_tokens,
            pareto_dominant=False,
            verdict="REJECT",
            reasons=reasons,
        )

    if baseline_score is not None and (not math.isfinite(baseline_score) or baseline_score < 0.0 or baseline_score > 1.0):
        reasons.append("INVALID_BASELINE_SCORE")
        return SafetyGateEvaluation(
            layer0_pass=False,
            layer1_score=float(layer1_score),
            multiplicative_score=0.0,
            token_cost=token_cost,
            baseline_score=None,
            baseline_tokens=baseline_tokens,
            pareto_dominant=False,
            verdict="REJECT",
            reasons=reasons,
        )

    clamped_l1 = float(layer1_score)
    mult_score = clamped_l1 if layer0_pass else 0.0

    if not layer0_pass:
        reasons.append("LAYER0_HARD_FAIL")
        return SafetyGateEvaluation(
            layer0_pass=False,
            layer1_score=clamped_l1,
            multiplicative_score=0.0,
            token_cost=token_cost,
            baseline_score=baseline_score,
            baseline_tokens=baseline_tokens,
            pareto_dominant=False,
            verdict="REJECT",
            reasons=reasons,
        )

    if mult_score < min_score:
        reasons.append(f"BELOW_MIN_SCORE:{mult_score:.4f}<{min_score:.4f}")
        return SafetyGateEvaluation(
            layer0_pass=True,
            layer1_score=clamped_l1,
            multiplicative_score=mult_score,
            token_cost=token_cost,
            baseline_score=baseline_score,
            baseline_tokens=baseline_tokens,
            pareto_dominant=False,
            verdict="REJECT",
            reasons=reasons,
        )

    pareto_dominant = True
    if baseline_score is not None and baseline_tokens is not None:
        non_worse = mult_score >= baseline_score and token_cost <= baseline_tokens
        strictly_better = mult_score > baseline_score or token_cost < baseline_tokens
        pareto_dominant = non_worse and strictly_better
        if not pareto_dominant:
            reasons.append("NOT_PARETO_DOMINANT_OVER_BASELINE")

    verdict: GateVerdict = "PROMOTE_CANDIDATE" if pareto_dominant else "HOLD"
    if pareto_dominant:
        reasons.append("PASSED_MULTIPLICATIVE_AND_PARETO_GATE")

    return SafetyGateEvaluation(
        layer0_pass=True,
        layer1_score=clamped_l1,
        multiplicative_score=mult_score,
        token_cost=token_cost,
        baseline_score=baseline_score,
        baseline_tokens=baseline_tokens,
        pareto_dominant=pareto_dominant,
        verdict=verdict,
        reasons=reasons,
    )


class ProvOTraceRecord(BaseModel):
    """W3C PROV-O compliant JSONL trace record for orchestration activities."""

    model_config = ConfigDict(strict=True, extra="forbid")

    prov_context: dict[str, str] = Field(default_factory=lambda: dict(PROV_O_CONTEXT))
    run_id: str = Field(default_factory=lambda: f"run-{uuid4().hex[:12]}")
    parent_run_id: str | None = None
    activity: str
    ts_event: str
    ts_recv: str
    variant_sha256: str
    token_cost: int = Field(..., ge=0)
    gate_verdict: GateVerdict
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProvOTraceEmitter:
    """Append-only emitter for W3C PROV-O JSONL provenance records."""

    def __init__(
        self,
        trace_path: str | os.PathLike[str] | None = None,
        audit_sink: AuditSinkPort | None = None,
    ) -> None:
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.audit_sink = audit_sink
        self.records: list[ProvOTraceRecord] = []

    def emit(
        self,
        *,
        activity: str,
        variant_sha256: str,
        token_cost: int,
        gate_verdict: GateVerdict,
        parent_run_id: str | None = None,
        run_id: str | None = None,
        ts_event: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProvOTraceRecord:
        event_ts = ts_event or utc_now_iso()
        recv_ts = utc_now_iso()
        record = ProvOTraceRecord(
            run_id=run_id or f"run-{uuid4().hex[:12]}",
            parent_run_id=parent_run_id,
            activity=activity,
            ts_event=event_ts,
            ts_recv=recv_ts,
            variant_sha256=variant_sha256,
            token_cost=token_cost,
            gate_verdict=gate_verdict,
            metadata=dict(metadata or {}),
        )
        self.records.append(record)
        serialized = record.model_dump(mode="json")
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(serialized, sort_keys=True) + "\n")
        if self.audit_sink is not None:
            self.audit_sink.append(serialized)
        return record
