"""Sprint 3 unit tests: Execution Supervisor budgets, halt at depth 0, drift, idempotency, and checkpoints."""

from lab.control_plane.contracts import ResourceBudget
from lab.control_plane.supervisor import ExecutionSupervisor, StepSpec
from src.adam.core.adapters.local import FileHaltLatch


def test_supervisor_checks_halt_latch_at_depth_zero(tmp_path):
    halt = tmp_path / ".adam_halt"
    halt.write_text("stop now", encoding="utf-8")
    sup = ExecutionSupervisor(FileHaltLatch(halt))
    called = []

    res = sup.execute_plan(
        run_id="R1",
        steps=[StepSpec(step_id="s0", agent_id="a1", idempotency_key="k0", depth=0)],
        context={"issuer": "ACME"},
        budget=ResourceBudget(),
        executor=lambda s, v: (called.append(s.step_id), 100, 1),
    )
    assert res.status == "HELD"
    assert "HALT_LATCH_ACTIVE" in res.reason
    assert called == []


def test_supervisor_enforces_recursion_depth_and_inherited_budget(tmp_path):
    sup = ExecutionSupervisor(FileHaltLatch(tmp_path / ".adam_halt"))
    deep_step = StepSpec(
        step_id="s0",
        agent_id="a1",
        idempotency_key="k0",
        depth=0,
        estimated_tokens=3000,
        children=(
            StepSpec(step_id="s1", agent_id="a2", idempotency_key="k1", depth=1, estimated_tokens=3000),
        ),
    )
    # Parent spends 3000 of 5000 -> child inherits 2000 remaining -> 3000 exceeds inherited budget
    res = sup.execute_plan(
        run_id="R2",
        steps=[deep_step],
        context={"issuer": "ACME"},
        budget=ResourceBudget(token_budget=5000, max_recursion_depth=2),
        executor=lambda s, v: ({"ok": s.step_id}, 3000, 0),
    )
    assert res.status == "HELD"
    assert res.reason == "TOKEN_BUDGET_EXCEEDED"
    assert "s0" in res.outcomes and "s1" not in res.outcomes

    # Depth exceeded
    too_deep = StepSpec(step_id="d3", agent_id="a1", idempotency_key="kd3", depth=3, estimated_tokens=100)
    res_depth = sup.execute_plan(
        run_id="R3",
        steps=[too_deep],
        context={"issuer": "ACME"},
        budget=ResourceBudget(max_recursion_depth=2),
        executor=lambda s, v: ("ok", 100, 0),
    )
    assert res_depth.status == "ABORTED"
    assert "MAX_RECURSION_DEPTH_EXCEEDED" in res_depth.reason


def test_supervisor_checkpoint_restart_and_idempotency(tmp_path):
    halt = tmp_path / ".adam_halt"
    sup = ExecutionSupervisor(FileHaltLatch(halt))
    calls: list[str] = []

    def flaky_exec(step: StepSpec, view):
        calls.append(step.step_id)
        if step.step_id == "s1" and len(calls) == 2:
            halt.write_text("mid-run pause", encoding="utf-8")
        return {"done": step.step_id}, 500, 1

    steps = [
        StepSpec(step_id="s0", agent_id="a1", idempotency_key="k0", estimated_tokens=500),
        StepSpec(step_id="s1", agent_id="a1", idempotency_key="k1", estimated_tokens=500),
        StepSpec(step_id="s2", agent_id="a1", idempotency_key="k2", estimated_tokens=500),
    ]
    ctx = {"issuer": "ACME", "leverage": 4.2}
    res1 = sup.execute_plan(
        run_id="R4",
        steps=steps,
        context=ctx,
        budget=ResourceBudget(checkpoint_interval=1),
        executor=flaky_exec,
    )
    assert res1.status == "HELD"
    assert len(res1.checkpoints) >= 1
    assert "s2" not in res1.outcomes

    # Clear halt and resume from latest verified checkpoint
    halt.unlink()
    res2 = sup.execute_plan(
        run_id="R4",
        steps=steps,
        context=ctx,
        budget=ResourceBudget(checkpoint_interval=1),
        executor=flaky_exec,
        resume_from=res1.checkpoints[-1],
    )
    assert res2.status == "COMPLETED"
    assert set(res2.outcomes.keys()) == {"s0", "s1", "s2"}
    assert calls.count("s0") == 1  # Never re-executed!


def test_supervisor_detects_context_drift_and_bounded_retries(tmp_path):
    sup = ExecutionSupervisor(FileHaltLatch(tmp_path / ".adam_halt"))
    ctx = {"issuer": "ACME", "leverage": 4.2}

    def mutating_exec(step: StepSpec, view):
        ctx["leverage"] = 9.9  # External drift!
        return "ok", 100, 0

    res = sup.execute_plan(
        run_id="R5",
        steps=[StepSpec(step_id="s0", agent_id="a1", idempotency_key="k0", estimated_tokens=100)],
        context=ctx,
        budget=ResourceBudget(),
        executor=mutating_exec,
    )
    assert res.status == "HELD"
    assert res.reason == "CONTEXT_SNAPSHOT_DRIFT"

    attempts = {"n": 0}

    def transient_exec(step: StepSpec, view):
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise RuntimeError("transient timeout")
        return "recovered", 100, 0

    res_retry = sup.execute_plan(
        run_id="R6",
        steps=[StepSpec(step_id="s0", agent_id="a1", idempotency_key="k0", estimated_tokens=100)],
        context={"issuer": "ACME"},
        budget=ResourceBudget(retry_budget=2),
        executor=transient_exec,
    )
    assert res_retry.status == "COMPLETED"
    assert res_retry.retries_spent == 1


def test_supervisor_nested_grandchildren_budget_and_default_depth_enforcement(tmp_path):
    sup = ExecutionSupervisor(FileHaltLatch(tmp_path / ".adam_halt"))
    # BUG_0005: nested children using default depth=0 must still obey max_recursion_depth=0
    nested_default = StepSpec(
        step_id="p0",
        agent_id="a1",
        idempotency_key="kp0",
        estimated_tokens=100,
        children=(StepSpec(step_id="c0", agent_id="a1", idempotency_key="kc0", estimated_tokens=100),),
    )
    res_no_rec = sup.execute_plan(
        run_id="R7",
        steps=[nested_default],
        context={"x": 1},
        budget=ResourceBudget(max_recursion_depth=0),
        executor=lambda s, v: ("ok", 100, 0),
    )
    assert res_no_rec.status == "ABORTED"
    assert "MAX_RECURSION_DEPTH_EXCEEDED:1" in res_no_rec.reason

    # BUG_0003: multiple grandchildren under an intermediate step share intermediate ledger budget
    tree = StepSpec(
        step_id="root",
        agent_id="a1",
        idempotency_key="kr",
        estimated_tokens=1000,
        children=(
            StepSpec(
                step_id="mid",
                agent_id="a1",
                idempotency_key="km",
                estimated_tokens=1000,
                children=(
                    StepSpec(step_id="gc1", agent_id="a1", idempotency_key="kg1", estimated_tokens=1500),
                    StepSpec(step_id="gc2", agent_id="a1", idempotency_key="kg2", estimated_tokens=1500),
                ),
            ),
        ),
    )
    res_gc = sup.execute_plan(
        run_id="R8",
        steps=[tree],
        context={"x": 1},
        budget=ResourceBudget(token_budget=4000, max_recursion_depth=3),
        executor=lambda s, v: ("ok", s.estimated_tokens, 0),
    )
    # 1000 + 1000 + 1500 = 3500 spent; gc2 needs 1500 -> 5000 > 4000 -> HELD
    assert res_gc.status == "HELD"
    assert res_gc.reason == "TOKEN_BUDGET_EXCEEDED"
    assert "gc1" in res_gc.outcomes and "gc2" not in res_gc.outcomes


def test_supervisor_checkpoint_resumes_children_and_scopes_idempotency_by_context(tmp_path):
    halt = tmp_path / ".adam_halt"
    sup = ExecutionSupervisor(FileHaltLatch(halt))
    # BUG_0004: parent finishes & checkpoints, halt fires before child -> resume must run child
    tree = StepSpec(
        step_id="parent",
        agent_id="a1",
        idempotency_key="kp",
        estimated_tokens=200,
        children=(StepSpec(step_id="child", agent_id="a1", idempotency_key="kc", estimated_tokens=200),),
    )

    def halt_after_parent(step: StepSpec, view):
        if step.step_id == "parent":
            halt.write_text("pause before child", encoding="utf-8")
        return {"step": step.step_id, "v": view["v"]}, 200, 0

    r1 = sup.execute_plan(
        run_id="R9",
        steps=[tree],
        context={"v": 1},
        budget=ResourceBudget(checkpoint_interval=1, max_recursion_depth=2),
        executor=halt_after_parent,
    )
    assert r1.status == "HELD"
    assert "parent" in r1.outcomes and "child" not in r1.outcomes

    halt.unlink()
    r2 = sup.execute_plan(
        run_id="R9",
        steps=[tree],
        context={"v": 1},
        budget=ResourceBudget(checkpoint_interval=1, max_recursion_depth=2),
        executor=lambda s, v: ({"step": s.step_id, "v": v["v"]}, 200, 0),
        resume_from=r1.checkpoints[-1],
    )
    assert r2.status == "COMPLETED"
    assert "child" in r2.outcomes

    # BUG_0008: refreshed context must NOT reuse stale idempotency cache from previous context
    r3 = sup.execute_plan(
        run_id="R9",
        steps=[StepSpec(step_id="parent", agent_id="a1", idempotency_key="kp", estimated_tokens=200)],
        context={"v": 2},
        budget=ResourceBudget(),
        executor=lambda s, v: ({"step": s.step_id, "v": v["v"]}, 200, 0),
    )
    assert r3.status == "COMPLETED"
    assert r3.outcomes["parent"].output["v"] == 2


def test_supervisor_holds_when_final_step_exceeds_wall_clock_deadline(tmp_path):
    import time

    sup = ExecutionSupervisor(FileHaltLatch(tmp_path / ".adam_halt"))

    def slow_exec(step: StepSpec, view):
        time.sleep(0.03)
        return "late", 100, 0

    res = sup.execute_plan(
        run_id="R10",
        steps=[StepSpec(step_id="s0", agent_id="a1", idempotency_key="k0", estimated_tokens=100)],
        context={"x": 1},
        budget=ResourceBudget(latency_deadline_ms=10),
        executor=slow_exec,
    )
    assert res.status == "HELD"
    assert res.reason == "WALL_CLOCK_DEADLINE_EXCEEDED"


def test_supervisor_cached_checkpoint_recovery_charges_budget(tmp_path):
    sup = ExecutionSupervisor(FileHaltLatch(tmp_path / ".adam_halt"))
    steps = [
        StepSpec(step_id="s0", agent_id="a1", idempotency_key="k0", estimated_tokens=600, tool_calls=1),
        StepSpec(step_id="s1", agent_id="a1", idempotency_key="k1", estimated_tokens=600, tool_calls=1),
    ]
    # Run s0 once to populate idempotency cache (600 tokens, 1 tool call)
    r1 = sup.execute_plan(
        run_id="R11",
        steps=[steps[0]],
        context={"x": 1},
        budget=ResourceBudget(token_budget=1000, tool_call_budget=5),
        executor=lambda s, v: ("ok", 600, 1),
    )
    assert r1.status == "COMPLETED"
    # Resume with tight budget (1000 tokens): s0 cached (600) + s1 (600) must exceed 1000 and HOLD
    r2 = sup.execute_plan(
        run_id="R11",
        steps=steps,
        context={"x": 1},
        budget=ResourceBudget(token_budget=1000, tool_call_budget=5),
        executor=lambda s, v: ("ok", 600, 1),
    )
    assert r2.status == "HELD"
    assert r2.reason == "TOKEN_BUDGET_EXCEEDED"
    assert r2.tokens_spent == 600

