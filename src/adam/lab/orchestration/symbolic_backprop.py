"""Module C.1 (Recursive): Symbolic Backpropagation (TextGrad) from Layer 1 Judge critiques."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.adam.core.ports import HaltLatchPort
from src.adam.core.verify import PROTECTED_ASSETS
from src.adam.lab.orchestration._governance import (
    GateVerdict,
    Layer1RubricScore,
    ProvOTraceEmitter,
    canonical_sha256,
    check_halt_latch,
    evaluate_promotion_gate,
)

DEFAULT_PROMPT_TARGET = "prompt_library/top50_adam_prompts.yaml"
DEFAULT_PATCH_OUTPUT_DIR = Path("state/proposed_patches")

PROTECTED_MARKERS: tuple[str, ...] = ("h_ver", "golden", "pdil", "manifest", "constitution", "halt")

CritiqueSeverity = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class ProtectedAssetTargetError(PermissionError):
    """Raised when a textual gradient targets a protected evaluator or governance asset."""


def _ensure_target_not_protected(target_artifact: str) -> None:
    normalized = target_artifact.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.lstrip("/")
    lowered = normalized.lower()
    if normalized in PROTECTED_ASSETS or any(marker in lowered for marker in PROTECTED_MARKERS):
        raise ProtectedAssetTargetError(
            f"Refusing to generate textual gradient for protected asset: {target_artifact}"
        )


class ChallengerCritique(BaseModel):
    """Structured critique produced by an AdversarialChallenger / Layer 1 Judge."""

    model_config = ConfigDict(strict=True, extra="forbid")

    critique_id: str = Field(..., min_length=1)
    trace_id: str = Field(..., min_length=1)
    failure_mode: str = Field(..., min_length=1)
    severity: CritiqueSeverity = "MEDIUM"
    layer0_pass: bool = True
    rubric_score: Layer1RubricScore
    suggested_direction: str = Field(..., min_length=1)
    target_artifact: str = DEFAULT_PROMPT_TARGET
    target_key: str | None = None
    proposed_threshold: float | None = None
    current_threshold: float | None = None
    token_cost: int = Field(default=0, ge=0)


class TextualGradient(BaseModel):
    """Candidate textual gradient diff targeting prompts or JSONLogic rule thresholds.

    Never auto-applied; persisted as a candidate patch under ``state/proposed_patches/``.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    gradient_id: str = Field(..., min_length=1)
    target_artifact: str = Field(..., min_length=1)
    failure_mode: str = Field(..., min_length=1)
    proposed_patch: str = Field(..., min_length=1)
    expected_delta: float = Field(..., ge=-1.0, le=1.0)
    gate_verdict: GateVerdict
    variant_sha256: str = Field(..., min_length=64, max_length=64)
    auto_applied: Literal[False] = False


def _build_unified_patch(critique: ChallengerCritique, trace: Mapping[str, Any]) -> str:
    artifact = critique.target_artifact
    key = critique.target_key or str(trace.get("rule_id") or trace.get("prompt_id") or "default_policy")

    if artifact.endswith(".json") or "jsonlogic" in artifact.lower():
        old_val = critique.current_threshold if critique.current_threshold is not None else 0.85
        new_val = critique.proposed_threshold if critique.proposed_threshold is not None else round(old_val + 0.05, 4)
        return "\n".join(
            [
                f"--- a/{artifact}",
                f"+++ b/{artifact}",
                f"@@ -1,1 +1,1 @@ jsonLogic:{key}",
                f'-  "{key}_threshold": {json.dumps(old_val)}',
                f'+  "{key}_threshold": {json.dumps(new_val)}',
            ]
        )

    return "\n".join(
        [
            f"--- a/{artifact}",
            f"+++ b/{artifact}",
            f"@@ -1,1 +1,1 @@ prompt:{key}",
            f"-# failure_mode: {critique.failure_mode}",
            f"+# guardrail({critique.failure_mode}): {critique.suggested_direction}",
        ]
    )


def _estimate_expected_delta(critique: ChallengerCritique) -> float:
    weighted = critique.rubric_score.weighted_score
    headroom = max(0.0, 1.0 - weighted)
    severity_factor = {"LOW": 0.15, "MEDIUM": 0.30, "HIGH": 0.45, "CRITICAL": 0.55}[critique.severity]
    return round(min(headroom, headroom * severity_factor), 4)


class SymbolicBackpropagator:
    """Generates non-auto-applied ``TextualGradient`` candidate patches from traces and critiques."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str] = DEFAULT_PATCH_OUTPUT_DIR,
        *,
        halt_latch: HaltLatchPort | None = None,
        halt_file: str | os.PathLike[str] = ".adam_halt",
        trace_emitter: ProvOTraceEmitter | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.halt_latch = halt_latch
        self.halt_file = halt_file
        self.trace_emitter = trace_emitter or ProvOTraceEmitter()

    def generate_gradient(
        self,
        trace: Mapping[str, Any],
        critique: ChallengerCritique,
        *,
        baseline_score: float | None = None,
        baseline_tokens: int | None = None,
        parent_run_id: str | None = None,
    ) -> tuple[TextualGradient, Path]:
        """Compute a ``TextualGradient`` and write it to ``output_dir`` without mutating targets."""
        check_halt_latch(self.halt_latch, self.halt_file)
        _ensure_target_not_protected(critique.target_artifact)

        proposed_patch = _build_unified_patch(critique, trace)
        expected_delta = _estimate_expected_delta(critique)
        projected_score = min(1.0, round(critique.rubric_score.weighted_score + expected_delta, 6))

        gate = evaluate_promotion_gate(
            critique.layer0_pass,
            projected_score,
            critique.token_cost,
            baseline_score=baseline_score,
            baseline_tokens=baseline_tokens,
        )
        # Candidate patches require offline replay verification before promotion.
        patch_verdict: GateVerdict = "REJECT" if gate.verdict == "REJECT" else "HOLD"

        variant_sha = canonical_sha256(
            {
                "target_artifact": critique.target_artifact,
                "failure_mode": critique.failure_mode,
                "proposed_patch": proposed_patch,
                "trace_id": critique.trace_id,
            }
        )
        gradient = TextualGradient(
            gradient_id=f"grad-{variant_sha[:12]}",
            target_artifact=critique.target_artifact,
            failure_mode=critique.failure_mode,
            proposed_patch=proposed_patch,
            expected_delta=expected_delta,
            gate_verdict=patch_verdict,
            variant_sha256=variant_sha,
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        patch_path = self.output_dir / f"{gradient.gradient_id}.json"
        patch_path.write_text(
            json.dumps(gradient.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        self.trace_emitter.emit(
            activity="symbolic_backprop",
            variant_sha256=variant_sha,
            token_cost=critique.token_cost,
            gate_verdict=patch_verdict,
            parent_run_id=parent_run_id or critique.trace_id,
            metadata={
                "gradient_id": gradient.gradient_id,
                "target_artifact": gradient.target_artifact,
                "failure_mode": gradient.failure_mode,
                "patch_file": str(patch_path),
                "expected_delta": expected_delta,
            },
        )
        return gradient, patch_path
