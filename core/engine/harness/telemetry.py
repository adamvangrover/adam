"""Turn telemetry state machine and single-line ``[STATE:...]`` header emitter."""

from __future__ import annotations

from typing import Dict, FrozenSet, Literal, Optional

from pydantic import BaseModel, Field

HarnessState = Literal[
    "INIT",
    "CLARIFY",
    "ROUTE",
    "PROVISION",
    "EXECUTE",
    "VERIFY",
    "ARBITRATE",
    "CLOSE",
]
HarnessMode = Literal["EXECUTE", "BLUEPRINT", "HYBRID"]

ALLOWED_TRANSITIONS: Dict[HarnessState, FrozenSet[HarnessState]] = {
    "INIT": frozenset({"CLARIFY", "ROUTE", "CLOSE"}),
    "CLARIFY": frozenset({"CLARIFY", "ROUTE", "CLOSE"}),
    "ROUTE": frozenset({"PROVISION", "CLARIFY", "CLOSE"}),
    "PROVISION": frozenset({"EXECUTE", "CLOSE"}),
    "EXECUTE": frozenset({"VERIFY", "CLOSE"}),
    "VERIFY": frozenset({"ARBITRATE", "EXECUTE", "CLOSE"}),
    "ARBITRATE": frozenset({"EXECUTE", "CLOSE"}),
    "CLOSE": frozenset({"CLOSE"}),
}


class InvalidStateTransitionError(ValueError):
    """Raised when ``TurnTelemetry.transition`` attempts a disallowed state transition."""


class TurnTelemetry(BaseModel):
    state: HarnessState = "INIT"
    mode: HarnessMode = "EXECUTE"
    task_id: str = Field(..., min_length=1)
    tier: Optional[str] = None
    primary_model: Optional[str] = None
    verifier_model: Optional[str] = None
    layer0_status: Optional[str] = None
    arbitration_decision: Optional[str] = None
    turn: int = Field(default=0, ge=0)

    def transition(
        self,
        to_state: HarnessState,
        *,
        mode: Optional[HarnessMode] = None,
        tier: Optional[str] = None,
        primary_model: Optional[str] = None,
        verifier_model: Optional[str] = None,
        layer0_status: Optional[str] = None,
        arbitration_decision: Optional[str] = None,
    ) -> "TurnTelemetry":
        """Validate and apply a state transition, returning the next ``TurnTelemetry``."""
        if to_state not in ALLOWED_TRANSITIONS[self.state]:
            raise InvalidStateTransitionError(
                f"Cannot transition TurnTelemetry from {self.state} to {to_state}"
            )
        updates: dict[str, object] = {"state": to_state, "turn": self.turn + 1}
        if mode is not None:
            updates["mode"] = mode
        if tier is not None:
            updates["tier"] = tier
        if primary_model is not None:
            updates["primary_model"] = primary_model
        if verifier_model is not None:
            updates["verifier_model"] = verifier_model
        if layer0_status is not None:
            updates["layer0_status"] = layer0_status
        if arbitration_decision is not None:
            updates["arbitration_decision"] = arbitration_decision
        return self.model_copy(update=updates)

    def emit_header(self) -> str:
        """Emit the single-line ``[STATE:...]`` telemetry header."""
        parts = [
            f"STATE:{self.state}",
            f"MODE:{self.mode}",
            f"TASK:{self.task_id}",
            f"TIER:{self.tier or 'UNSET'}",
            f"L0:{self.layer0_status or 'PENDING'}",
            f"TURN:{self.turn}",
        ]
        if self.primary_model:
            parts.append(f"PRIMARY:{self.primary_model}")
        if self.verifier_model:
            parts.append(f"VERIFIER:{self.verifier_model}")
        if self.arbitration_decision:
            parts.append(f"DECISION:{self.arbitration_decision}")
        return "[" + " | ".join(parts) + "]"
