"""Sprint 3: Execution Supervisor — bounded recursion, inherited budgets, checkpoints, and recovery.

Reuses Path A ``HaltLatchPort`` and ``ContextFabric`` for fail-closed halt checks (including depth 0)
and context drift detection. Restartable from verified checkpoints with idempotency protection.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from lab.control_plane.contracts import ResourceBudget
from src.adam.core.context_fabric import ContextFabric, context_digest
from src.adam.core.ports import HaltLatchPort


class StepSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str = Field(..., min_length=1)
    agent_id: str = Field(..., min_length=1)
    idempotency_key: str = Field(..., min_length=1)
    estimated_tokens: int = Field(1000, ge=0)
    tool_calls: int = Field(0, ge=0)
    depth: int = Field(0, ge=0)
    children: tuple["StepSpec", ...] = ()


StepSpec.model_rebuild()


class StepOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str
    agent_id: str
    idempotency_key: str
    depth: int
    tokens_used: int
    tool_calls_used: int
    retries_used: int
    output: Any
    context_sha256: str


class ExecutionCheckpoint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    completed_steps: dict[str, StepOutcome]
    tokens_spent: int
    tool_calls_spent: int
    retries_spent: int
    context_sha256: str
    checkpoint_sha256: str

    def verify_integrity(self) -> bool:
        expected = context_digest(
            {
                "run_id": self.run_id,
                "completed_steps": {k: v.model_dump(mode="json") for k, v in self.completed_steps.items()},
                "tokens_spent": self.tokens_spent,
                "tool_calls_spent": self.tool_calls_spent,
                "retries_spent": self.retries_spent,
                "context_sha256": self.context_sha256,
            }
        )
        return expected == self.checkpoint_sha256


@dataclass
class BudgetLedger:
    token_budget: int
    tool_call_budget: int
    retry_budget: int
    max_recursion_depth: int
    max_concurrency: int
    latency_deadline_ms: int
    started_monotonic: float = field(default_factory=time.monotonic)
    tokens_spent: int = 0
    tool_calls_spent: int = 0
    retries_spent: int = 0
    parent: Optional["BudgetLedger"] = None

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.token_budget - self.tokens_spent)

    @property
    def elapsed_ms(self) -> float:
        return (time.monotonic() - self.started_monotonic) * 1000.0

    def charge(self, tokens: int, tool_calls: int) -> None:
        cur: Optional[BudgetLedger] = self
        while cur is not None:
            cur.tokens_spent += tokens
            cur.tool_calls_spent += tool_calls
            cur = cur.parent

    def child_view(self) -> "BudgetLedger":
        """Child branch inherits parent's remaining budget rather than a fresh allocation."""
        return BudgetLedger(
            token_budget=self.remaining_tokens,
            tool_call_budget=max(0, self.tool_call_budget - self.tool_calls_spent),
            retry_budget=max(0, self.retry_budget - self.retries_spent),
            max_recursion_depth=self.max_recursion_depth,
            max_concurrency=self.max_concurrency,
            latency_deadline_ms=max(1, int(self.latency_deadline_ms - self.elapsed_ms)),
            started_monotonic=time.monotonic(),
            parent=self,
        )


@dataclass(frozen=True)
class ExecutionResult:
    status: str  # COMPLETED | HELD | ABORTED
    reason: str
    outcomes: dict[str, StepOutcome]
    tokens_spent: int
    tool_calls_spent: int
    retries_spent: int
    checkpoints: tuple[ExecutionCheckpoint, ...]
    context_sha256: str


StepExecutorFn = Callable[[StepSpec, Any], tuple[Any, int, int]]


class ExecutionSupervisor:
    """Deterministic supervisor enforcing recursion, budgets, halt latch, drift, idempotency, and checkpoints."""

    def __init__(
        self,
        halt_latch: HaltLatchPort,
        context_fabric: Optional[ContextFabric] = None,
    ) -> None:
        self.halt_latch = halt_latch
        self.fabric = context_fabric or ContextFabric()
        self._idempotency_cache: dict[str, StepOutcome] = {}

    def _make_checkpoint(
        self,
        run_id: str,
        outcomes: dict[str, StepOutcome],
        ledger: BudgetLedger,
        ctx_hash: str,
    ) -> ExecutionCheckpoint:
        payload = {
            "run_id": run_id,
            "completed_steps": {k: v.model_dump(mode="json") for k, v in outcomes.items()},
            "tokens_spent": ledger.tokens_spent,
            "tool_calls_spent": ledger.tool_calls_spent,
            "retries_spent": ledger.retries_spent,
            "context_sha256": ctx_hash,
        }
        return ExecutionCheckpoint(
            run_id=run_id,
            completed_steps=dict(outcomes),
            tokens_spent=ledger.tokens_spent,
            tool_calls_spent=ledger.tool_calls_spent,
            retries_spent=ledger.retries_spent,
            context_sha256=ctx_hash,
            checkpoint_sha256=context_digest(payload),
        )

    def execute_plan(
        self,
        *,
        run_id: str,
        steps: Sequence[StepSpec],
        context: dict[str, Any],
        budget: ResourceBudget,
        executor: StepExecutorFn,
        resume_from: Optional[ExecutionCheckpoint] = None,
    ) -> ExecutionResult:
        ctx_hash = self.fabric.freeze(context)
        outcomes: dict[str, StepOutcome] = {}
        checkpoints: list[ExecutionCheckpoint] = []
        ledger = BudgetLedger(
            token_budget=budget.token_budget,
            tool_call_budget=budget.tool_call_budget,
            retry_budget=budget.retry_budget,
            max_recursion_depth=budget.max_recursion_depth,
            max_concurrency=budget.max_concurrency,
            latency_deadline_ms=budget.latency_deadline_ms,
        )

        if resume_from is not None:
            if not resume_from.verify_integrity():
                return ExecutionResult("ABORTED", "CHECKPOINT_INTEGRITY_FAILED", {}, 0, 0, 0, (), ctx_hash)
            if resume_from.context_sha256 != ctx_hash:
                return ExecutionResult("HELD", "CHECKPOINT_CONTEXT_DRIFT", {}, 0, 0, 0, (), ctx_hash)
            outcomes.update(resume_from.completed_steps)
            ledger.tokens_spent = resume_from.tokens_spent
            ledger.tool_calls_spent = resume_from.tool_calls_spent
            ledger.retries_spent = resume_from.retries_spent

        steps_since_ckpt = 0

        def _run_step(step: StepSpec, active_ledger: BudgetLedger, current_depth: int = 0) -> Optional[tuple[str, str]]:
            nonlocal steps_since_ckpt
            if self.halt_latch.is_halted():
                return ("HELD", f"HALT_LATCH_ACTIVE:{self.halt_latch.reason() or 'halted'}")
            effective_depth = max(step.depth, current_depth)
            if effective_depth > active_ledger.max_recursion_depth:
                return ("ABORTED", f"MAX_RECURSION_DEPTH_EXCEEDED:{effective_depth}")
            if active_ledger.elapsed_ms > active_ledger.latency_deadline_ms:
                return ("HELD", "WALL_CLOCK_DEADLINE_EXCEEDED")

            idem_key = f"{run_id}:{ctx_hash}:{step.idempotency_key}"
            if step.step_id not in outcomes:
                if idem_key in self._idempotency_cache:
                    cached = self._idempotency_cache[idem_key]
                    if active_ledger.tokens_spent + cached.tokens_used > active_ledger.token_budget:
                        return ("HELD", "TOKEN_BUDGET_EXCEEDED")
                    if active_ledger.tool_calls_spent + cached.tool_calls_used > active_ledger.tool_call_budget:
                        return ("HELD", "TOOL_CALL_BUDGET_EXCEEDED")
                    active_ledger.charge(cached.tokens_used, cached.tool_calls_used)
                    outcomes[step.step_id] = cached
                else:
                    if active_ledger.tokens_spent + step.estimated_tokens > active_ledger.token_budget:
                        return ("HELD", "TOKEN_BUDGET_EXCEEDED")
                    if active_ledger.tool_calls_spent + step.tool_calls > active_ledger.tool_call_budget:
                        return ("HELD", "TOOL_CALL_BUDGET_EXCEEDED")

                    view = self.fabric.view(ctx_hash)
                    retries = 0
                    while True:
                        if self.halt_latch.is_halted():
                            return ("HELD", f"HALT_LATCH_ACTIVE:{self.halt_latch.reason() or 'halted'}")
                        if active_ledger.elapsed_ms > active_ledger.latency_deadline_ms:
                            return ("HELD", "WALL_CLOCK_DEADLINE_EXCEEDED")
                        try:
                            out_val, tok_used, tools_used = executor(step, view)
                            break
                        except Exception as exc:
                            if retries >= active_ledger.retry_budget or ledger.retries_spent >= ledger.retry_budget:
                                return ("ABORTED", f"STEP_FAILED_RETRIES_EXHAUSTED:{type(exc).__name__}:{exc}")
                            retries += 1
                            ledger.retries_spent += 1

                    if active_ledger.elapsed_ms > active_ledger.latency_deadline_ms:
                        return ("HELD", "WALL_CLOCK_DEADLINE_EXCEEDED")
                    if self.fabric.verify(ctx_hash, context):
                        return ("HELD", "CONTEXT_SNAPSHOT_DRIFT")
                    if active_ledger.tokens_spent + tok_used > active_ledger.token_budget:
                        return ("HELD", "TOKEN_BUDGET_EXCEEDED_POST_STEP")
                    if active_ledger.tool_calls_spent + tools_used > active_ledger.tool_call_budget:
                        return ("HELD", "TOOL_CALL_BUDGET_EXCEEDED_POST_STEP")

                    active_ledger.charge(tok_used, tools_used)
                    outcome = StepOutcome(
                        step_id=step.step_id,
                        agent_id=step.agent_id,
                        idempotency_key=step.idempotency_key,
                        depth=effective_depth,
                        tokens_used=tok_used,
                        tool_calls_used=tools_used,
                        retries_used=retries,
                        output=out_val,
                        context_sha256=ctx_hash,
                    )
                    outcomes[step.step_id] = outcome
                    self._idempotency_cache[idem_key] = outcome
                    steps_since_ckpt += 1
                    if steps_since_ckpt >= budget.checkpoint_interval:
                        checkpoints.append(self._make_checkpoint(run_id, outcomes, ledger, ctx_hash))
                        steps_since_ckpt = 0

            for child in step.children:
                child_ledger = active_ledger.child_view()
                err = _run_step(child, child_ledger, effective_depth + 1)
                if err is not None:
                    return err
            return None

        for top_step in steps:
            err = _run_step(top_step, ledger)
            if err is not None:
                status, reason = err
                return ExecutionResult(
                    status=status,
                    reason=reason,
                    outcomes=outcomes,
                    tokens_spent=ledger.tokens_spent,
                    tool_calls_spent=ledger.tool_calls_spent,
                    retries_spent=ledger.retries_spent,
                    checkpoints=tuple(checkpoints),
                    context_sha256=ctx_hash,
                )

        return ExecutionResult(
            status="COMPLETED",
            reason="ALL_STEPS_SUCCEEDED",
            outcomes=outcomes,
            tokens_spent=ledger.tokens_spent,
            tool_calls_spent=ledger.tool_calls_spent,
            retries_spent=ledger.retries_spent,
            checkpoints=tuple(checkpoints),
            context_sha256=ctx_hash,
        )
