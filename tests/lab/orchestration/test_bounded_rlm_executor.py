"""Unit tests for Module D: Bounded Recursive Map-Reduce Executor & `.adam_halt` at depth 0, 1, 2."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.adam.lab.orchestration import (
    BoundedRecursiveExecutor,
    HaltLatchTriggeredError,
    LeafResult,
    ProvOTraceEmitter,
    RecursionLimitError,
    TokenBudgetExceededError,
    canonical_sha256,
)


async def _deterministic_map(chunk: str, depth: int) -> LeafResult:
    return LeafResult(
        chunk_id=f"chunk-{chunk}",
        depth=depth,
        summary=f"sum({chunk})",
        metrics={"leverage": float(len(chunk))},
        tokens_used=500,
        sha256=canonical_sha256({"chunk": chunk, "depth": depth}),
    )


@pytest.mark.asyncio
async def test_bounded_rlm_deterministic_leaf_to_root_aggregation(tmp_path: Path) -> None:
    emitter = ProvOTraceEmitter(trace_path=tmp_path / "rlm_prov.jsonl")
    executor = BoundedRecursiveExecutor(
        max_depth=3,
        max_total_tokens=50_000,
        halt_file=tmp_path / ".adam_halt",
        trace_emitter=emitter,
    )
    chunks = ["10k_a", "10k_b", "10q_c", "8k_d"]

    res1 = await executor.execute(chunks, _deterministic_map, branching_factor=2, parent_run_id="edgar-001")
    res2 = await executor.execute(chunks, _deterministic_map, branching_factor=2, parent_run_id="edgar-001")

    assert res1.root_sha256 == res2.root_sha256
    assert res1.leaf_count == 4
    assert res1.total_tokens_used == 2000
    assert res1.depth == 0
    assert len(emitter.records) >= 7  # 4 leaves + 3 internal reduces (per run)


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger_depth", [0, 1, 2])
async def test_adam_halt_immediate_abort_at_recursion_depth_0_1_2(tmp_path: Path, trigger_depth: int) -> None:
    halt_file = tmp_path / ".adam_halt"
    emitter = ProvOTraceEmitter(trace_path=tmp_path / f"halt_d{trigger_depth}.jsonl")

    if trigger_depth == 0:
        halt_file.write_text("halt at depth 0", encoding="utf-8")

    # 8 chunks with branching_factor=2 reaches depths 0 -> 1 -> 2 -> 3
    chunks = [f"filing_{i}" for i in range(8)]
    calls_seen = 0

    class DepthArmedHaltLatch:
        """Simulates `.adam_halt` appearing mid-execution at a specific recursion depth."""

        def __init__(self) -> None:
            self.armed = trigger_depth == 0

        def is_halted(self) -> bool:
            return self.armed or halt_file.exists()

        def reason(self) -> str | None:
            return f"halt triggered at depth {trigger_depth}" if self.is_halted() else None

    latch = DepthArmedHaltLatch()
    executor = BoundedRecursiveExecutor(
        max_depth=3,
        max_total_tokens=50_000,
        halt_latch=latch,
        halt_file=halt_file,
        trace_emitter=emitter,
    )

    original_execute_node = executor._execute_node

    async def _arming_wrapper(
        chunks: list[str],
        depth: int,
        map_fn,  # type: ignore[no-untyped-def]
        reduce_fn,  # type: ignore[no-untyped-def]
        branching_factor: int,
        parent_run_id: str | None,
    ):  # type: ignore[no-untyped-def]
        nonlocal calls_seen
        calls_seen += 1
        if depth == trigger_depth:
            halt_file.write_text(f"halt at depth {trigger_depth}", encoding="utf-8")
            latch.armed = True
        return await original_execute_node(chunks, depth, map_fn, reduce_fn, branching_factor, parent_run_id)

    executor._execute_node = _arming_wrapper  # type: ignore[method-assign]

    with pytest.raises(HaltLatchTriggeredError) as exc_info:
        await executor.execute(chunks, _deterministic_map, branching_factor=2)

    assert exc_info.value.depth == trigger_depth
    assert any(r.gate_verdict == "HALTED" and r.metadata.get("depth") == trigger_depth for r in emitter.records)


@pytest.mark.asyncio
async def test_bounded_rlm_enforces_max_depth_and_token_circuit_breaker(tmp_path: Path) -> None:
    # 5 chunks with branching_factor=2 requires depth 3; max_depth=1 must fail closed
    shallow = BoundedRecursiveExecutor(max_depth=1, max_total_tokens=50_000, halt_file=tmp_path / ".adam_halt")
    with pytest.raises(RecursionLimitError):
        await shallow.execute(["a", "b", "c", "d", "e"], _deterministic_map, branching_factor=2)

    # 4 chunks * 500 tokens = 2000 > max_total_tokens=1200 must trip token circuit-breaker
    tight = BoundedRecursiveExecutor(max_depth=3, max_total_tokens=1200, halt_file=tmp_path / ".adam_halt")
    with pytest.raises(TokenBudgetExceededError):
        await tight.execute(["a", "b", "c", "d"], _deterministic_map, branching_factor=2)

    # Pre-check prevents invoking map_fn on subsequent chunks once budget is already exhausted
    calls = 0

    async def _counting_map(chunk: str, depth: int) -> LeafResult:
        nonlocal calls
        calls += 1
        return await _deterministic_map(chunk, depth)

    exact_cap = BoundedRecursiveExecutor(max_depth=3, max_total_tokens=1000, halt_file=tmp_path / ".adam_halt")
    with pytest.raises(TokenBudgetExceededError):
        await exact_cap.execute(["a", "b", "c"], _counting_map, branching_factor=2)
    assert calls == 2  # 2 * 500 == 1000; 3rd chunk rejected before map_fn runs

    # Halt triggered during single-chunk map_fn must abort instead of returning success
    halt_file = tmp_path / ".adam_halt_mid"

    async def _halting_map(chunk: str, depth: int) -> LeafResult:
        halt_file.write_text("mid-call halt", encoding="utf-8")
        return await _deterministic_map(chunk, depth)

    halted_exec = BoundedRecursiveExecutor(max_depth=3, max_total_tokens=50_000, halt_file=halt_file)
    with pytest.raises(HaltLatchTriggeredError):
        await halted_exec.execute(["only_chunk"], _halting_map, branching_factor=2)
