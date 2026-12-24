"""Unit tests for Module B: Offline MCTS workflow topology search over executable DAGs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from src.adam.lab.orchestration import (
    HaltLatchTriggeredError,
    ProvOTraceEmitter,
    WorkflowEdge,
    WorkflowGraph,
    WorkflowMCTS,
    WorkflowNode,
    insert_verifier,
    parallelize_nodes,
    prune_redundant_node,
    swap_model_tier,
)


@dataclass(frozen=True)
class ReplayCase:
    case_id: str
    requires_verifier: bool
    base_groundedness: float
    base_rigor: float
    base_compliance: float


FIVE_CASE_FIXTURE: tuple[ReplayCase, ...] = (
    ReplayCase("case-1", requires_verifier=True, base_groundedness=0.72, base_rigor=0.70, base_compliance=0.80),
    ReplayCase("case-2", requires_verifier=True, base_groundedness=0.74, base_rigor=0.72, base_compliance=0.82),
    ReplayCase("case-3", requires_verifier=False, base_groundedness=0.76, base_rigor=0.75, base_compliance=0.85),
    ReplayCase("case-4", requires_verifier=True, base_groundedness=0.70, base_rigor=0.71, base_compliance=0.78),
    ReplayCase("case-5", requires_verifier=False, base_groundedness=0.78, base_rigor=0.74, base_compliance=0.84),
)

TIER_TOKEN_COST = {"T0": 150, "T3": 500, "T4": 700, "T2": 900, "T1": 2200, "T1-P": 2600}


class MockFiveCaseReplayEvaluator:
    """Deterministic offline 5-case replay simulator for testing MCTS convergence."""

    def evaluate(self, graph: WorkflowGraph) -> tuple[bool, float, int]:
        has_verifier = any(n.is_verifier for n in graph.nodes)
        has_parallel = any(n.parallel_group is not None for n in graph.nodes)
        has_redundant = any(n.node_id == "redundant_logger" for n in graph.nodes)

        total_tokens = sum(TIER_TOKEN_COST[n.model_tier] for n in graph.nodes)
        if has_parallel:
            total_tokens = int(total_tokens * 0.9)

        scores: list[float] = []
        layer0_ok = True
        for case in FIVE_CASE_FIXTURE:
            if case.requires_verifier and not has_verifier:
                # Baseline lacks verifier: passes Layer 0 only if a T1 node is present, else fails
                if not any(n.model_tier == "T1" for n in graph.nodes):
                    layer0_ok = False
            g = min(1.0, case.base_groundedness + (0.16 if has_verifier else 0.0))
            r = min(1.0, case.base_rigor + (0.12 if has_verifier else 0.0) - (0.04 if has_redundant else 0.0))
            c = min(1.0, case.base_compliance + (0.10 if has_verifier else 0.0))
            scores.append(0.45 * g + 0.35 * r + 0.20 * c)

        avg_l1 = round(sum(scores) / len(scores), 6)
        return layer0_ok, avg_l1, total_tokens


def _baseline_graph() -> WorkflowGraph:
    return WorkflowGraph(
        graph_id="baseline-underwriting",
        nodes=[
            WorkflowNode(node_id="intake", role="intake", model_tier="T1", required=True),
            WorkflowNode(node_id="redundant_logger", role="logger", model_tier="T1", required=False),
            WorkflowNode(node_id="underwriter", role="underwriter", model_tier="T1", required=True),
        ],
        edges=[
            WorkflowEdge(edge_id="e1", source="intake", target="redundant_logger", transition="sequential"),
            WorkflowEdge(edge_id="e2", source="redundant_logger", target="underwriter", transition="sequential"),
        ],
    )


def test_atomic_mutation_operators_and_dag_cycle_validation() -> None:
    g0 = _baseline_graph()
    g_ver = insert_verifier(g0, "e1")
    assert any(n.is_verifier for n in g_ver.nodes)

    g_par = parallelize_nodes(g0, "intake", "redundant_logger")
    assert len({n.parallel_group for n in g_par.nodes if n.node_id in ("intake", "redundant_logger")}) == 1

    g_tier = swap_model_tier(g0, "intake", "T3")
    assert next(n for n in g_tier.nodes if n.node_id == "intake").model_tier == "T3"

    g_pruned = prune_redundant_node(g0, "redundant_logger")
    assert all(n.node_id != "redundant_logger" for n in g_pruned.nodes)
    assert any(e.source == "intake" and e.target == "underwriter" for e in g_pruned.edges)

    with pytest.raises(ValueError, match="cycle"):
        WorkflowGraph(
            graph_id="cyclic",
            nodes=[
                WorkflowNode(node_id="a", role="a", model_tier="T2"),
                WorkflowNode(node_id="b", role="b", model_tier="T2"),
            ],
            edges=[
                WorkflowEdge(edge_id="ab", source="a", target="b"),
                WorkflowEdge(edge_id="ba", source="b", target="a"),
            ],
        )


def test_mcts_deterministic_convergence_on_five_case_replay(tmp_path: Path) -> None:
    evaluator = MockFiveCaseReplayEvaluator()
    emitter_a = ProvOTraceEmitter(trace_path=tmp_path / "mcts_a.jsonl")
    emitter_b = ProvOTraceEmitter(trace_path=tmp_path / "mcts_b.jsonl")

    mcts_a = WorkflowMCTS(evaluator, seed=1337, halt_file=tmp_path / ".adam_halt", trace_emitter=emitter_a)
    mcts_b = WorkflowMCTS(evaluator, seed=1337, halt_file=tmp_path / ".adam_halt", trace_emitter=emitter_b)

    res_a = mcts_a.search(_baseline_graph(), iterations=30, parent_run_id="mcts-root")
    res_b = mcts_b.search(_baseline_graph(), iterations=30, parent_run_id="mcts-root")

    assert res_a.best_graph.sha256() == res_b.best_graph.sha256()
    assert res_a.best_layer1_score == res_b.best_layer1_score
    assert res_a.best_tokens == res_b.best_tokens
    assert res_a.best_layer0_pass is True
    assert res_a.best_layer1_score > res_a.baseline_layer1_score
    assert res_a.best_tokens < res_a.baseline_tokens
    assert res_a.gate_evaluation.verdict == "PROMOTE_CANDIDATE"
    assert len(emitter_a.records) == 31  # root + 30 iterations


def test_mcts_respects_adam_halt(tmp_path: Path) -> None:
    halt_file = tmp_path / ".adam_halt"
    halt_file.write_text("halt mcts", encoding="utf-8")
    mcts = WorkflowMCTS(MockFiveCaseReplayEvaluator(), halt_file=halt_file)
    with pytest.raises(HaltLatchTriggeredError):
        mcts.search(_baseline_graph(), iterations=5)


def test_mcts_prefers_promotable_candidate_over_costlier_non_pareto_graph(tmp_path: Path) -> None:
    class CostlierScoreEvaluator:
        def evaluate(self, graph: WorkflowGraph) -> tuple[bool, float, int]:
            if any(n.is_verifier for n in graph.nodes):
                # Higher score but MORE tokens than baseline -> NOT Pareto-dominant (HOLD)
                return True, 0.95, 9000
            if any(n.model_tier == "T3" for n in graph.nodes):
                # Strictly better score AND fewer tokens than baseline -> PROMOTE_CANDIDATE
                return True, 0.85, 4000
            return True, 0.75, 6600

    mcts = WorkflowMCTS(CostlierScoreEvaluator(), seed=42, halt_file=tmp_path / ".adam_halt")
    res = mcts.search(_baseline_graph(), iterations=15)
    assert res.gate_evaluation.verdict == "PROMOTE_CANDIDATE"
    assert res.best_tokens == 4000


def test_mutations_preserve_verifier_conditional_edges() -> None:
    g_ver = insert_verifier(_baseline_graph(), "e1")
    verifier_id = next(n.node_id for n in g_ver.nodes if n.is_verifier)

    # Parallelizing across a verifier must be rejected
    with pytest.raises(ValueError, match="verifier"):
        parallelize_nodes(g_ver, verifier_id, "redundant_logger")

    # Pruning a node guarded by a conditional verifier edge preserves the conditional bridge
    g_pruned = prune_redundant_node(g_ver, "redundant_logger")
    bridge = next(e for e in g_pruned.edges if e.source == verifier_id and e.target == "underwriter")
    assert bridge.transition == "conditional"
    assert bridge.condition == "layer0_pass"
