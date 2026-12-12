"""h_ctrl — pre-turn hook: turn cap and duplicate tool-call breaker, plus the bounded handoff loop."""
import json
import os
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterator, Optional, Tuple

from core.engine.harness.policy import POLICY_PATH, ControlPolicy, HarnessHalt
from core.schemas.agent_schema import AgentOutput

Dispatch = Callable[[str, Dict[str, Any]], Awaitable[Any]]


@dataclass
class TurnState:
    turns: int = 0
    tool_calls: Counter = field(default_factory=Counter)


def halt_latch_path() -> Path:
    """Out-of-band kill latch: ``$ADAM_HALT_FILE`` or ``<repo>/.adam_halt`` (same latch as the ``adam`` CLI)."""
    return Path(os.environ.get("ADAM_HALT_FILE") or POLICY_PATH.parents[1] / ".adam_halt")


_ACTIVE_STATE: ContextVar[Optional[TurnState]] = ContextVar("harness_turn_state", default=None)


def active_state() -> Optional[TurnState]:
    """The ``TurnState`` of the request running in this task, if any."""
    return _ACTIVE_STATE.get()


@contextmanager
def request_scope() -> Iterator[TurnState]:
    """Open a fresh ``TurnState`` per request; re-entrant calls in the same task share the outer one.

    Sequential requests never accumulate turns, concurrent asyncio tasks stay isolated, and an agent that
    recursively re-enters ``execute`` is still bounded by ``max_turns``.
    """
    state = _ACTIVE_STATE.get()
    if state is not None:
        yield state
        return
    state = TurnState()
    token = _ACTIVE_STATE.set(state)
    try:
        yield state
    finally:
        _ACTIVE_STATE.reset(token)


def pre_turn(state: TurnState, policy: ControlPolicy) -> None:
    """Count a turn; raise ``HarnessHalt`` when the kill latch is set or ``max_turns`` have already run."""
    latch = halt_latch_path()
    if latch.exists():
        raise HarnessHalt("kill_latch", {"latch": str(latch), "halted_before_turn": state.turns + 1,
                                         "prov:wasInvalidatedBy": "adam:kill_latch",
                                         "prov:invalidatedAtTime": datetime.now(timezone.utc).isoformat()})
    if state.turns >= policy.max_turns:
        raise HarnessHalt("turn_cap_exceeded", {"turns": state.turns, "max_turns": policy.max_turns})
    state.turns += 1


def record_tool_call(state: TurnState, name: str, arguments: Any, policy: ControlPolicy) -> None:
    """Raise ``HarnessHalt`` when the same (name, arguments) call repeats more than allowed."""
    signature = f"{name}:{json.dumps(arguments, sort_keys=True, default=str)}"
    state.tool_calls[signature] += 1
    if state.tool_calls[signature] > policy.max_duplicate_tool_calls:
        raise HarnessHalt("duplicate_tool_call", {"tool": name, "count": state.tool_calls[signature],
                                                  "max_duplicate_tool_calls": policy.max_duplicate_tool_calls})


def pending_handoff(result: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Return ``(next_step, metadata)`` if the result requests a follow-up that may run unattended."""
    metadata = result.metadata if isinstance(result, AgentOutput) else (
        result.get("metadata") if isinstance(result, dict) else None)
    if not isinstance(metadata, dict) or not metadata.get("next_step"):
        return None
    if metadata.get("hitl_required") or metadata.get("confidence_tier") == "hard_abort":
        return None
    return str(metadata["next_step"]), metadata


async def follow_handoffs(result: Any, dispatch: Dispatch, state: TurnState, policy: ControlPolicy) -> Any:
    """Dispatch ``metadata.next_step`` requests through the orchestrator until none remain.

    ``dispatch`` returns the next result, or ``None`` when the step is not routable (the loop stops and the
    request stays visible in the last result). Each hop is a turn and a tool call, so loops are bounded.
    """
    while (handoff := pending_handoff(result)) is not None:
        step, metadata = handoff
        pre_turn(state, policy)
        record_tool_call(state, f"handoff:{step}",
                         {"query": metadata.get("query"), "payload": metadata.get("payload")}, policy)
        nxt = await dispatch(step, metadata)
        if nxt is None:
            break
        result = nxt
    return result


# --- Blind-verifier dispatch control (additive) ------------------------------------------------------------------
UNBLINDING_KEYS = frozenset({"reasoning", "chain_of_thought", "cot", "thinking", "thoughts", "rationale", "scratchpad",
                             "stated_confidence", "confidence", "dag_confidence", "self_assessment", "answer"})


def strip_unblinding_fields(value: Any) -> Any:
    """Recursively drop chain-of-thought, free-text answers and stated confidence before verifier dispatch."""
    if isinstance(value, dict):
        return {k: strip_unblinding_fields(v) for k, v in value.items() if str(k).lower() not in UNBLINDING_KEYS}
    if isinstance(value, list):
        return [strip_unblinding_fields(v) for v in value]
    return value


def pre_verifier_dispatch(primary_family: str, verifier_family: str, primary_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Family isolation + blinding. Raises ``ValueError`` (before any verifier spend) on a same-family pair."""
    if not verifier_family or primary_family.strip().lower() == verifier_family.strip().lower():
        raise ValueError(f"blind verifier must come from a different family than {primary_family!r}")
    return strip_unblinding_fields(primary_payload)
