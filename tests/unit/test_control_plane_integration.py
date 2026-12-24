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
        auto_approve_hitl_by="risk_officer_01",
    )
    snap = rt.run_task(spec)
    assert snap.final_state == ControlState.COMPLETED
    assert snap.exit_code == 0
    assert len(snap.attributions) >= 2
    assert all(not a.unnecessary_dispatch for a in snap.attributions)

    cf = rt.counterfactual.analyze(snap)
    assert {c.scenario for c in cf} == {
        "different_model",
        "independent_verifier",
        "parallel_execution",
        "additional_evidence",
    }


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
