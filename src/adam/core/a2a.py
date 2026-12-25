"""A2A v1.0 governed handoff primitives: signed Agent Cards, task lifecycle, and blind challenge."""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field

from core.provenance.ledger import canonical_json

BLIND_STRIP_KEYS = frozenset({
    "chain_of_thought",
    "cot",
    "reasoning_trace",
    "scratchpad",
    "thoughts",
    "confidence",
    "self_reported_confidence",
    "conviction",
    "confidence_score",
})


class A2AError(RuntimeError):
    """Raised on A2A signature, authorization, or cross-family boundary failures."""


class CrossFamilyViolation(A2AError):
    """Raised when a Challenger shares the Producer's model family."""


class A2ATaskState(str, Enum):
    SUBMITTED = "SUBMITTED"
    WORKING = "WORKING"
    INPUT_REQUIRED = "INPUT_REQUIRED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


_VALID_TRANSITIONS: dict[A2ATaskState, frozenset[A2ATaskState]] = {
    A2ATaskState.SUBMITTED: frozenset({A2ATaskState.WORKING, A2ATaskState.FAILED}),
    A2ATaskState.WORKING: frozenset({
        A2ATaskState.INPUT_REQUIRED,
        A2ATaskState.COMPLETED,
        A2ATaskState.FAILED,
    }),
    A2ATaskState.INPUT_REQUIRED: frozenset({A2ATaskState.WORKING, A2ATaskState.FAILED}),
    A2ATaskState.COMPLETED: frozenset(),
    A2ATaskState.FAILED: frozenset(),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class AgentCard(BaseModel):
    """Signed identity and capability card for an A2A participant."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_id: str = Field(..., min_length=1)
    model_family: str = Field(..., min_length=1)
    version: str = "1.0"
    capabilities: tuple[str, ...] = ()
    allowed_tasks: tuple[str, ...] = ()
    signature: str = ""

    def _unsigned_payload(self) -> bytes:
        return canonical_json({
            "agent_id": self.agent_id,
            "model_family": self.model_family,
            "version": self.version,
            "capabilities": list(self.capabilities),
            "allowed_tasks": list(self.allowed_tasks),
        })

    def card_digest(self) -> str:
        return hashlib.sha256(self._unsigned_payload()).hexdigest()

    def signed(self, secret: str) -> AgentCard:
        sig = hmac.new(secret.encode("utf-8"), self._unsigned_payload(), hashlib.sha256).hexdigest()
        return self.model_copy(update={"signature": sig})

    def verify_signature(self, secret: str) -> bool:
        if not self.signature:
            return False
        expected = hmac.new(secret.encode("utf-8"), self._unsigned_payload(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(self.signature, expected)


class TaskAuthorization(BaseModel):
    """Task-scoped HMAC authorization token (never broad OAuth)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(..., min_length=1)
    producer_id: str = Field(..., min_length=1)
    challenger_id: str = Field(..., min_length=1)
    scope: str = Field(..., min_length=1)
    token: str = Field(..., min_length=1)

    @classmethod
    def issue(
        cls,
        task_id: str,
        producer_id: str,
        challenger_id: str,
        scope: str,
        secret: str,
    ) -> TaskAuthorization:
        msg = canonical_json({
            "task_id": task_id,
            "producer_id": producer_id,
            "challenger_id": challenger_id,
            "scope": scope,
        })
        tok = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
        return cls(
            task_id=task_id,
            producer_id=producer_id,
            challenger_id=challenger_id,
            scope=scope,
            token=tok,
        )

    def verify(self, secret: str) -> bool:
        expected = TaskAuthorization.issue(
            self.task_id, self.producer_id, self.challenger_id, self.scope, secret
        ).token
        return hmac.compare_digest(self.token, expected)


class A2ATask(BaseModel):
    """Stateful A2A handoff task with explicit lifecycle transitions."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(..., min_length=1)
    producer_id: str = Field(..., min_length=1)
    challenger_id: str = Field(..., min_length=1)
    state: A2ATaskState = A2ATaskState.SUBMITTED
    authorization: TaskAuthorization
    artifact: dict[str, Any] = Field(default_factory=dict)
    result: Optional[dict[str, Any]] = None
    history: list[dict[str, str]] = Field(default_factory=list)

    def transition(self, new_state: A2ATaskState, note: str = "") -> None:
        if new_state not in _VALID_TRANSITIONS[self.state]:
            raise A2AError(f"invalid A2A transition: {self.state.value} -> {new_state.value}")
        self.history.append({
            "from": self.state.value,
            "to": new_state.value,
            "at": _utc_now(),
            "note": note,
        })
        self.state = new_state


def strip_for_blind_challenge(artifact: Any) -> Any:
    """Recursively remove chain-of-thought and self-reported confidence from an artifact."""
    if isinstance(artifact, Mapping):
        return {
            k: strip_for_blind_challenge(v)
            for k, v in artifact.items()
            if str(k).lower() not in BLIND_STRIP_KEYS
        }
    if isinstance(artifact, list):
        return [strip_for_blind_challenge(item) for item in artifact]
    return artifact


def verify_cross_family(
    producer: AgentCard,
    challenger: AgentCard,
    secret: str | None = None,
) -> None:
    """Fail closed if cards are unsigned/invalid or share the same model family."""
    if secret is not None:
        if not producer.verify_signature(secret):
            raise A2AError(f"invalid signature on producer card {producer.agent_id!r}")
        if not challenger.verify_signature(secret):
            raise A2AError(f"invalid signature on challenger card {challenger.agent_id!r}")
    if producer.model_family.strip().lower() == challenger.model_family.strip().lower():
        raise CrossFamilyViolation(
            f"blind challenge requires distinct model families; both are {producer.model_family!r}"
        )
