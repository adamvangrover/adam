"""Module D (Recursive): Bounded Recursive Map-Reduce Executor for large multi-filing artifacts."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable, Sequence
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.adam.core.ports import HaltLatchPort
from src.adam.lab.orchestration._governance import (
    GateVerdict,
    HaltLatchTriggeredError,
    ProvOTraceEmitter,
    canonical_sha256,
    check_halt_latch,
)


class RecursionLimitError(RuntimeError):
    """Raised when recursive map-reduce exceeds ``max_depth``."""


class TokenBudgetExceededError(RuntimeError):
    """Raised when cumulative token usage trips ``max_total_tokens``."""


class LeafResult(BaseModel):
    """Deterministic leaf output produced by mapping a single artifact chunk."""

    model_config = ConfigDict(strict=True, extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    depth: int = Field(..., ge=0)
    summary: str
    metrics: dict[str, float] = Field(default_factory=dict)
    tokens_used: int = Field(..., ge=0)
    sha256: str = Field(..., min_length=64, max_length=64)


class AggregatedResult(BaseModel):
    """Deterministic leaf-to-root aggregation schema for bounded recursive map-reduce."""

    model_config = ConfigDict(strict=True, extra="forbid")

    run_id: str = Field(..., min_length=1)
    depth: int = Field(..., ge=0)
    summary: str
    metrics: dict[str, float] = Field(default_factory=dict)
    total_tokens_used: int = Field(..., ge=0)
    leaf_count: int = Field(..., ge=1)
    child_hashes: list[str] = Field(default_factory=list)
    root_sha256: str = Field(..., min_length=64, max_length=64)
    verdict: GateVerdict = "HOLD"


MapFn = Callable[[str, int], Awaitable[LeafResult]]
ReduceFn = Callable[[Sequence[AggregatedResult], int], Awaitable[AggregatedResult]]


def default_deterministic_reduce(children: Sequence[AggregatedResult], depth: int, run_id: str) -> AggregatedResult:
    """Deterministically combine child ``AggregatedResult`` objects from leaves to root."""
    ordered = sorted(children, key=lambda c: c.root_sha256)
    metric_keys = sorted({k for child in ordered for k in child.metrics})
    merged_metrics: dict[str, float] = {}
    for key in metric_keys:
        vals = [child.metrics[key] for child in ordered if key in child.metrics]
        merged_metrics[key] = round(sum(vals) / float(len(vals)), 6)

    child_hashes = [child.root_sha256 for child in ordered]
    summary = " | ".join(child.summary for child in ordered)
    total_tokens = sum(child.total_tokens_used for child in ordered)
    leaf_count = sum(child.leaf_count for child in ordered)
    root_sha = canonical_sha256(
        {
            "depth": depth,
            "child_hashes": child_hashes,
            "metrics": merged_metrics,
            "leaf_count": leaf_count,
        }
    )
    return AggregatedResult(
        run_id=run_id,
        depth=depth,
        summary=summary,
        metrics=merged_metrics,
        total_tokens_used=total_tokens,
        leaf_count=leaf_count,
        child_hashes=child_hashes,
        root_sha256=root_sha,
        verdict="HOLD",
    )


class BoundedRecursiveExecutor:
    """Depth- and token-bounded async map-reduce executor with `.adam_halt` checks at every depth."""

    def __init__(
        self,
        max_depth: int = 3,
        max_total_tokens: int = 50000,
        *,
        halt_latch: HaltLatchPort | None = None,
        halt_file: str | os.PathLike[str] = ".adam_halt",
        trace_emitter: ProvOTraceEmitter | None = None,
    ) -> None:
        if max_depth < 0:
            raise ValueError("max_depth must be >= 0")
        if max_total_tokens <= 0:
            raise ValueError("max_total_tokens must be positive")
        self.max_depth = max_depth
        self.max_total_tokens = max_total_tokens
        self.halt_latch = halt_latch
        self.halt_file = halt_file
        self.trace_emitter = trace_emitter or ProvOTraceEmitter()
        self._cumulative_tokens = 0
        self._token_lock = asyncio.Lock()

    async def _check_budget_available(self, depth: int, parent_run_id: str | None) -> None:
        async with self._token_lock:
            if self._cumulative_tokens >= self.max_total_tokens:
                self.trace_emitter.emit(
                    activity="rlm_step",
                    variant_sha256=canonical_sha256({"depth": depth, "cumulative_tokens": self._cumulative_tokens}),
                    token_cost=0,
                    gate_verdict="REJECT",
                    parent_run_id=parent_run_id,
                    metadata={"depth": depth, "reason": "TOKEN_CIRCUIT_BREAKER_PRECHECK"},
                )
                raise TokenBudgetExceededError(
                    f"Cumulative token budget already exhausted at depth {depth}: "
                    f"{self._cumulative_tokens} >= {self.max_total_tokens}"
                )

    async def _charge_tokens(self, tokens: int, depth: int, parent_run_id: str | None) -> int:
        async with self._token_lock:
            projected = self._cumulative_tokens + tokens
            if projected > self.max_total_tokens:
                self.trace_emitter.emit(
                    activity="rlm_step",
                    variant_sha256=canonical_sha256({"depth": depth, "projected_tokens": projected}),
                    token_cost=tokens,
                    gate_verdict="REJECT",
                    parent_run_id=parent_run_id,
                    metadata={"depth": depth, "reason": "TOKEN_CIRCUIT_BREAKER", "projected": projected},
                )
                raise TokenBudgetExceededError(
                    f"Cumulative token budget exceeded at depth {depth}: {projected} > {self.max_total_tokens}"
                )
            self._cumulative_tokens = projected
            return self._cumulative_tokens

    def _guard_halt(self, depth: int, parent_run_id: str | None) -> None:
        try:
            check_halt_latch(self.halt_latch, self.halt_file, depth=depth)
        except HaltLatchTriggeredError:
            self.trace_emitter.emit(
                activity="rlm_step",
                variant_sha256=canonical_sha256({"depth": depth, "halted": True}),
                token_cost=0,
                gate_verdict="HALTED",
                parent_run_id=parent_run_id,
                metadata={"depth": depth, "reason": "ADAM_HALT_LATCH"},
            )
            raise

    async def execute(
        self,
        chunks: Sequence[str],
        map_fn: MapFn,
        reduce_fn: ReduceFn | None = None,
        *,
        branching_factor: int = 2,
        parent_run_id: str | None = None,
    ) -> AggregatedResult:
        """Execute bounded recursive map-reduce over ``chunks`` with deterministic aggregation."""
        if not chunks:
            raise ValueError("chunks must be non-empty")
        if branching_factor < 2:
            raise ValueError("branching_factor must be >= 2")

        self._cumulative_tokens = 0
        return await self._execute_node(
            chunks=list(chunks),
            depth=0,
            map_fn=map_fn,
            reduce_fn=reduce_fn,
            branching_factor=branching_factor,
            parent_run_id=parent_run_id,
        )

    async def _execute_node(
        self,
        chunks: list[str],
        depth: int,
        map_fn: MapFn,
        reduce_fn: ReduceFn | None,
        branching_factor: int,
        parent_run_id: str | None,
    ) -> AggregatedResult:
        self._guard_halt(depth=depth, parent_run_id=parent_run_id)
        if depth > self.max_depth:
            raise RecursionLimitError(f"Recursion depth {depth} exceeds max_depth={self.max_depth}")

        step_run_id = f"rlm-d{depth}-{uuid4().hex[:8]}"

        if len(chunks) == 1:
            await self._check_budget_available(depth=depth, parent_run_id=parent_run_id)
            leaf = await map_fn(chunks[0], depth)
            self._guard_halt(depth=depth, parent_run_id=parent_run_id)
            await self._charge_tokens(leaf.tokens_used, depth=depth, parent_run_id=parent_run_id)
            root_sha = canonical_sha256(
                {"depth": depth, "chunk_id": leaf.chunk_id, "leaf_sha256": leaf.sha256, "metrics": leaf.metrics}
            )
            result = AggregatedResult(
                run_id=step_run_id,
                depth=depth,
                summary=leaf.summary,
                metrics=dict(leaf.metrics),
                total_tokens_used=leaf.tokens_used,
                leaf_count=1,
                child_hashes=[leaf.sha256],
                root_sha256=root_sha,
                verdict="HOLD",
            )
            self.trace_emitter.emit(
                activity="rlm_step",
                variant_sha256=result.root_sha256,
                token_cost=leaf.tokens_used,
                gate_verdict=result.verdict,
                parent_run_id=parent_run_id,
                run_id=step_run_id,
                metadata={"depth": depth, "node_type": "leaf", "chunk_id": leaf.chunk_id},
            )
            return result

        if depth == self.max_depth:
            raise RecursionLimitError(
                f"Cannot split {len(chunks)} chunks further at max_depth={self.max_depth}"
            )

        partition_size = max(1, (len(chunks) + branching_factor - 1) // branching_factor)
        partitions = [chunks[i : i + partition_size] for i in range(0, len(chunks), partition_size)]

        child_results: list[AggregatedResult] = []
        for part in partitions:
            child_res = await self._execute_node(
                chunks=part,
                depth=depth + 1,
                map_fn=map_fn,
                reduce_fn=reduce_fn,
                branching_factor=branching_factor,
                parent_run_id=step_run_id,
            )
            child_results.append(child_res)

        self._guard_halt(depth=depth, parent_run_id=parent_run_id)
        if reduce_fn is not None:
            aggregated = await reduce_fn(child_results, depth)
            self._guard_halt(depth=depth, parent_run_id=parent_run_id)
        else:
            aggregated = default_deterministic_reduce(child_results, depth=depth, run_id=step_run_id)

        self.trace_emitter.emit(
            activity="rlm_step",
            variant_sha256=aggregated.root_sha256,
            token_cost=0,
            gate_verdict=aggregated.verdict,
            parent_run_id=parent_run_id,
            run_id=step_run_id,
            metadata={"depth": depth, "node_type": "reduce", "children": len(child_results)},
        )
        return aggregated
