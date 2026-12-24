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
