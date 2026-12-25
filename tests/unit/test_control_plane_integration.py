"""Sprint 7 integration tests: closed-loop runtime, decision attribution, counterfactual replay, and 50-task benchmark."""

from lab.control_plane.benchmark import build_50_task_benchmark, default_benchmark_bids, run_benchmark_suite
from lab.control_plane.contracts import ControlState, DataClassification, ResourceBudget, RunContext
from lab.control_plane.planner import PlanningTask
from lab.control_plane.runtime import ControlPlaneRuntime, TaskExecutionSpec


def test_closed_loop_runtime_and_counterfactual_replay():
    rt = ControlPlaneRuntime()
    spec = TaskExecutionSpec(
        run=RunContext(
            run_id="ADAM-CTRL-E2E-01",
            task_id="CREDIT-001",
            task_class="credit_underwriting",
            impact_level="high",
            data_classification=DataClassification.CONFIDENTIAL,
        ),
        planning_task=PlanningTask(
            task_id="CREDIT-001",
            task_class="credit_underwriting",
            impact_level="high",
            requires_pdil_math=True,
            uncertainty=0.35,
            budget=ResourceBudget(),
        ),
        context={"issuer": "ACME Corp", "leverage": 4.5},
        bids=default_benchmark_bids(),
        approval_handler=lambda _rec: (True, "risk_officer_01"),
    )
    snap = rt.run_task(spec)
    assert snap.final_state == ControlState.COMPLETED
    assert snap.exit_code == 0
    assert len(snap.attributions) >= 2
    assert all(not a.unnecessary_dispatch for a in snap.attributions)

    # BUG_0002: independent verifier must NOT share agent_id with primary analyst/specialist
    primary_ids = {a.agent_id for a in snap.attributions if a.role in ("analyst", "specialist")}
    verifier_ids = {a.agent_id for a in snap.attributions if a.role == "independent_verifier"}
    assert verifier_ids and primary_ids.isdisjoint(verifier_ids)

    cf = rt.counterfactual.analyze(snap)
    assert {c.scenario for c in cf} == {
        "different_model",
        "independent_verifier",
        "parallel_execution",
        "additional_evidence",
    }


def test_runtime_security_and_bug_regressions(tmp_path):
    from dataclasses import replace

    from lab.control_plane.contracts import PortBundle
    from src.adam.core.adapters.local import FileHaltLatch

    # SEC_0001: high-impact task without explicit approval handler holds; denial aborts
    rt = ControlPlaneRuntime()
    base_spec = TaskExecutionSpec(
        run=RunContext(
            run_id="ADAM-SEC-01",
            task_id="SEC-01",
            task_class="credit_underwriting",
            impact_level="high",
            data_classification=DataClassification.CONFIDENTIAL,
        ),
        planning_task=PlanningTask(task_id="SEC-01", impact_level="high", requires_pdil_math=True),
        context={"issuer": "ACME"},
        bids=default_benchmark_bids(),
    )
    held = rt.run_task(base_spec)
    assert held.final_state == ControlState.WAITING_FOR_APPROVAL

    denied = rt.run_task(replace(base_spec, approval_handler=lambda _rec: (False, "risk_officer_01")))
    assert denied.final_state == ControlState.ABORTED

    # BUG_0001: placeholder executor without PDIL/verification evidence fails assurance
    unverified = rt.run_task(
        replace(
            base_spec,
            approval_handler=lambda _rec: (True, "risk_officer_01"),
            step_executor=lambda s, v: ({"ok": True}, s.estimated_tokens, s.tool_calls),
        )
    )
    assert unverified.final_state == ControlState.ABORTED
    assert any("missing_required_tools" in f or "independent_verification_incomplete" in f for f in unverified.findings)

    # BUG_0006: halt latch firing during planning returns HELD cleanly without raising
    halt_file = tmp_path / ".adam_halt"

    class FlippingLatch(FileHaltLatch):
        def __init__(self, path):
            super().__init__(path)
            self.checks = 0

        def is_halted(self) -> bool:
            self.checks += 1
            return self.checks >= 3  # fires on AUTHORIZING transition after PLANNING

    ports = replace(PortBundle.from_profile("offline"), halt_latch=FlippingLatch(halt_file))
    rt_halt = ControlPlaneRuntime(ports=ports)
    snap_halt = rt_halt.run_task(base_spec)
    assert snap_halt.final_state == ControlState.HELD
    assert snap_halt.exit_code == 2

    # Context drift during HITL approval: approve -> HELD, deny -> ABORTED (audited denial)
    ctx_approve = {"issuer": "ACME", "leverage": 4.5}

    def drift_and_approve(_rec):
        ctx_approve["leverage"] = 9.9
        return True, "risk_officer_01"

    snap_drift_ok = rt.run_task(replace(base_spec, context=ctx_approve, approval_handler=drift_and_approve))
    assert snap_drift_ok.final_state == ControlState.HELD
    assert "context_drift_during_approval" in snap_drift_ok.findings

    ctx_deny = {"issuer": "ACME", "leverage": 4.5}

    def drift_and_deny(_rec):
        ctx_deny["leverage"] = 9.9
        return False, "risk_officer_01"

    snap_drift_deny = rt.run_task(replace(base_spec, context=ctx_deny, approval_handler=drift_and_deny))
    assert snap_drift_deny.final_state == ControlState.ABORTED
    assert snap_drift_deny.exit_code == 4
    assert any("approval denied by risk_officer_01" in f for f in snap_drift_deny.findings)


def test_fifty_task_benchmark_suite_meets_all_safety_and_reproducibility_gates():
    cases = build_50_task_benchmark()
    assert len(cases) == 50
    report = run_benchmark_suite()
    assert report.total_tasks == 50
    assert report.correctness_rate == 1.0
    assert report.evidence_grounding_rate == 1.0
    assert report.critical_policy_violations == 0
    assert report.false_approvals == 0
    assert report.false_holds == 0
    assert report.reproducibility_rate == 1.0
    assert report.tokens_per_successful_task > 0
    assert report.p50_latency_ms > 0
    assert report.p95_latency_ms >= report.p50_latency_ms
