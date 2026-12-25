"""Sprint 4 unit tests: Strategic Planner constrained MCTS, 5-case fixture, and hard safety constraints."""

from lab.control_plane.contracts import ResourceBudget
from lab.control_plane.planner import (
    FIVE_CASE_MCTS_FIXTURES,
    GraphMutation,
    PlanningTask,
    StrategicPlanner,
    WorkflowGraph,
    WorkflowNode,
    evaluate_graph,
)


def test_five_case_mcts_fixture_is_deterministic_and_feasible():
    planner = StrategicPlanner()
    for task in FIVE_CASE_MCTS_FIXTURES:
        r1 = planner.plan(task, max_iterations=30)
        r2 = planner.plan(task, max_iterations=30)
        assert r1.workflow_sha256 == r2.workflow_sha256
        assert r1.evaluation.feasible, f"{task.task_id} infeasible: {r1.evaluation.hard_violations}"
        assert r1.evaluation.total_tokens <= task.budget.token_budget
        assert r1.evaluation.critical_latency_ms <= task.budget.latency_deadline_ms


def test_high_uncertainty_and_high_impact_require_independent_verifier():
    planner = StrategicPlanner()
    task = PlanningTask(
        task_id="UNC-01",
        impact_level="low",
        requires_pdil_math=True,
        uncertainty=0.50,
    )
    res = planner.plan(task, max_iterations=25)
    assert res.evaluation.feasible
    assert res.selected_graph.has_role("independent_verifier")
    assert res.selected_graph.has_role("deterministic_validator")


def test_hard_constraints_cannot_be_outweighed_by_efficiency():
    planner = StrategicPlanner()
    task = PlanningTask(task_id="HARD-01", impact_level="high", requires_pdil_math=True)
    cheap_unsafe = WorkflowGraph(
        nodes=(WorkflowNode(node_id="tiny", role="analyst", estimated_tokens=50, estimated_latency_ms=50, reliability=0.99),)
    )
    ev = evaluate_graph(cheap_unsafe, task, planner.policy)
    assert not ev.feasible
    assert "missing_mandatory_pdil_validator" in ev.hard_violations
    assert "missing_mandatory_independent_verifier" in ev.hard_violations
    assert ev.score < 0.0


def test_all_ten_mutations_exist():
    assert len(GraphMutation) == 10


def test_tight_budget_rejects_oversized_graph():
    planner = StrategicPlanner()
    task = PlanningTask(
        task_id="TIGHT-01",
        impact_level="low",
        requires_pdil_math=False,
        budget=ResourceBudget(token_budget=100, latency_deadline_ms=100),
    )
    res = planner.plan(task, max_iterations=10)
    assert not res.evaluation.feasible
    assert "token_budget_exceeded" in res.evaluation.hard_violations
