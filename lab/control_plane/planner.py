"""Sprint 4: Strategic Planner — Constrained MCTS over workflow DAGs with uncertainty-triggered verification
and resource-aware marginal-value stopping.

Hard constraints (policy violations, missing mandatory assurance, budget breaches) cannot be traded off
against efficiency. Deterministic given a seed and task profile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from lab.control_plane.contracts import ControlPolicy, ResourceBudget, load_control_policy
from src.adam.core.context_fabric import context_digest


class GraphMutation(str, Enum):
    ADD_INDEPENDENT_VERIFIER = "ADD_INDEPENDENT_VERIFIER"
    SPLIT_SUBTASKS = "SPLIT_SUBTASKS"
    PARALLELIZE_TASKS = "PARALLELIZE_TASKS"
    CHANGE_MODEL_TIER = "CHANGE_MODEL_TIER"
    REPLACE_WITH_SPECIALIST = "REPLACE_WITH_SPECIALIST"
    RETRIEVE_ADDITIONAL_EVIDENCE = "RETRIEVE_ADDITIONAL_EVIDENCE"
    REMOVE_REDUNDANT_STEP = "REMOVE_REDUNDANT_STEP"
    ADD_DETERMINISTIC_VALIDATOR = "ADD_DETERMINISTIC_VALIDATOR"
    TRIGGER_ADVERSARIAL_REVIEW = "TRIGGER_ADVERSARIAL_REVIEW"
    STOP_MARGINAL_VALUE = "STOP_MARGINAL_VALUE"


class WorkflowNode(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    role: str  # analyst | specialist | evidence_retriever | deterministic_validator | independent_verifier | adversarial
    model_tier: str = "tier_1"
    estimated_tokens: int = Field(4000, ge=0)
    estimated_latency_ms: int = Field(2500, ge=0)
    reliability: float = Field(0.90, ge=0.0, le=1.0)
    parallel_group: Optional[str] = None
    redundant: bool = False


class WorkflowGraph(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    nodes: tuple[WorkflowNode, ...]
    edges: tuple[tuple[str, str], ...] = ()
    applied_mutations: tuple[GraphMutation, ...] = ()

    def graph_sha256(self) -> str:
        return context_digest(self.model_dump(mode="json"))

    def total_tokens(self) -> int:
        return sum(n.estimated_tokens for n in self.nodes)

    def critical_path_latency_ms(self) -> int:
        grouped: dict[str, int] = {}
        sequential = 0
        for n in self.nodes:
            if n.parallel_group:
                grouped[n.parallel_group] = max(grouped.get(n.parallel_group, 0), n.estimated_latency_ms)
            else:
                sequential += n.estimated_latency_ms
        return sequential + sum(grouped.values())

    def has_role(self, role: str) -> bool:
        return any(n.role == role for n in self.nodes)


class PlanningTask(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    task_class: str = "credit_underwriting"
    impact_level: str = "low"
    requires_pdil_math: bool = True
    uncertainty: float = Field(0.15, ge=0.0, le=1.0)
    model_disagreement: float = Field(0.05, ge=0.0, le=1.0)
    source_quality: float = Field(0.85, ge=0.0, le=1.0)
    budget: ResourceBudget = Field(default_factory=ResourceBudget)


@dataclass(frozen=True)
class PlanEvaluation:
    feasible: bool
    hard_violations: tuple[str, ...]
    score: float
    expected_quality: float
    total_tokens: int
    critical_latency_ms: int
    error_propagation: float
    failure_concentration: float


@dataclass(frozen=True)
class PlanResult:
    selected_graph: WorkflowGraph
    evaluation: PlanEvaluation
    workflow_sha256: str
    planner_variant_sha256: str
    iterations_run: int
    stopped_by_marginal_value: bool


def evaluate_graph(graph: WorkflowGraph, task: PlanningTask, policy: ControlPolicy) -> PlanEvaluation:
    violations: list[str] = []
    tokens = graph.total_tokens()
    latency = graph.critical_path_latency_ms()

    if tokens > task.budget.token_budget:
        violations.append("token_budget_exceeded")
    if latency > task.budget.latency_deadline_ms:
        violations.append("latency_deadline_exceeded")
    if task.requires_pdil_math and not graph.has_role("deterministic_validator"):
        violations.append("missing_mandatory_pdil_validator")

    needs_verifier = (
        task.impact_level in policy.high_impact_levels
        or task.uncertainty >= policy.planner.uncertainty_trigger_threshold
        or task.model_disagreement >= policy.planner.disagreement_trigger_threshold
    )
    if needs_verifier and not graph.has_role("independent_verifier"):
        violations.append("missing_mandatory_independent_verifier")

    roles = {n.role for n in graph.nodes}
    coverage = min(1.0, 0.50 + 0.12 * len(roles))
    evidence = min(1.0, task.source_quality + (0.12 if "evidence_retriever" in roles else 0.0))
    verification = 0.95 if "independent_verifier" in roles else 0.55
    if "adversarial" in roles:
        verification = min(1.0, verification + 0.05)
    mean_rel = sum(n.reliability for n in graph.nodes) / max(1, len(graph.nodes))

    # Error propagation drops with deterministic validator & verifier
    err_prop = max(0.02, (1.0 - mean_rel) * (0.5 if "deterministic_validator" in roles else 1.0))
    tiers = {n.model_tier for n in graph.nodes}
    fail_conc = round(1.0 / max(1, len(tiers)), 4)

    expected_quality = round(
        0.30 * coverage + 0.25 * evidence + 0.25 * verification + 0.20 * (1.0 - err_prop), 6
    )
    cost_penalty = 0.15 * min(1.0, tokens / task.budget.token_budget) + 0.10 * min(
        1.0, latency / task.budget.latency_deadline_ms
    )
    score = round(expected_quality - cost_penalty - 0.05 * fail_conc, 6) if not violations else -1.0
    return PlanEvaluation(
        feasible=not violations,
        hard_violations=tuple(violations),
        score=score,
        expected_quality=expected_quality,
        total_tokens=tokens,
        critical_latency_ms=latency,
        error_propagation=round(err_prop, 4),
        failure_concentration=fail_conc,
    )


def apply_mutation(graph: WorkflowGraph, mutation: GraphMutation) -> Optional[WorkflowGraph]:
    nodes = list(graph.nodes)
    edges = list(graph.edges)
    idx = len(nodes) + 1

    if mutation == GraphMutation.ADD_INDEPENDENT_VERIFIER:
        if graph.has_role("independent_verifier"):
            return None
        nid = f"verifier_{idx}"
        nodes.append(WorkflowNode(node_id=nid, role="independent_verifier", model_tier="tier_2",
                                  estimated_tokens=3000, estimated_latency_ms=2200, reliability=0.96))
        edges.append((nodes[-2].node_id, nid))
    elif mutation == GraphMutation.ADD_DETERMINISTIC_VALIDATOR:
        if graph.has_role("deterministic_validator"):
            return None
        nid = f"pdil_{idx}"
        nodes.append(WorkflowNode(node_id=nid, role="deterministic_validator", model_tier="rust_pdil",
                                  estimated_tokens=200, estimated_latency_ms=150, reliability=0.999))
        edges.append((nodes[-2].node_id, nid))
    elif mutation == GraphMutation.RETRIEVE_ADDITIONAL_EVIDENCE:
        if graph.has_role("evidence_retriever"):
            return None
        nid = f"evidence_{idx}"
        nodes.append(WorkflowNode(node_id=nid, role="evidence_retriever", model_tier="tier_3",
                                  estimated_tokens=2000, estimated_latency_ms=1200, reliability=0.94))
    elif mutation == GraphMutation.TRIGGER_ADVERSARIAL_REVIEW:
        if graph.has_role("adversarial"):
            return None
        nid = f"adversarial_{idx}"
        nodes.append(WorkflowNode(node_id=nid, role="adversarial", model_tier="tier_2_alt",
                                  estimated_tokens=3500, estimated_latency_ms=2600, reliability=0.95))
    elif mutation == GraphMutation.SPLIT_SUBTASKS:
        if len(nodes) >= 6:
            return None
        nid = f"subtask_{idx}"
        nodes.append(WorkflowNode(node_id=nid, role="specialist", model_tier="tier_2",
                                  estimated_tokens=2500, estimated_latency_ms=1800, reliability=0.93))
    elif mutation == GraphMutation.PARALLELIZE_TASKS:
        unparallel = [i for i, n in enumerate(nodes) if n.parallel_group is None and n.role in ("analyst", "specialist")]
        if len(unparallel) < 2:
            return None
        for i in unparallel[:2]:
            nodes[i] = nodes[i].model_copy(update={"parallel_group": "pg_1"})
    elif mutation == GraphMutation.CHANGE_MODEL_TIER:
        changed = False
        for i, n in enumerate(nodes):
            if n.model_tier == "tier_1" and n.role == "analyst":
                nodes[i] = n.model_copy(update={"model_tier": "tier_2", "estimated_tokens": int(n.estimated_tokens * 0.8),
                                                "reliability": min(0.95, n.reliability + 0.02)})
                changed = True
                break
        if not changed:
            return None
    elif mutation == GraphMutation.REPLACE_WITH_SPECIALIST:
        changed = False
        for i, n in enumerate(nodes):
            if n.role == "analyst":
                nodes[i] = n.model_copy(update={"role": "specialist", "estimated_tokens": int(n.estimated_tokens * 0.75),
                                                "estimated_latency_ms": int(n.estimated_latency_ms * 0.85),
                                                "reliability": min(0.97, n.reliability + 0.04)})
                changed = True
                break
        if not changed:
            return None
    elif mutation == GraphMutation.REMOVE_REDUNDANT_STEP:
        redundant = [i for i, n in enumerate(nodes) if n.redundant]
        if not redundant:
            return None
        nodes.pop(redundant[0])
    elif mutation == GraphMutation.STOP_MARGINAL_VALUE:
        return graph

    return WorkflowGraph(
        nodes=tuple(nodes),
        edges=tuple(edges),
        applied_mutations=(*graph.applied_mutations, mutation),
    )


@dataclass
class _MctsNode:
    graph: WorkflowGraph
    evaluation: PlanEvaluation
    parent: Optional["_MctsNode"] = None
    visits: int = 0
    total_reward: float = 0.0
    children: list["_MctsNode"] = field(default_factory=list)


class StrategicPlanner:
    """Constrained MCTS workflow planner with mandatory-assurance and marginal-value stopping."""

    def __init__(self, policy: Optional[ControlPolicy] = None) -> None:
        self.policy = policy or load_control_policy()
        self.planner_variant_sha256 = context_digest(
            {"planner": "constrained_mcts_v31", "policy_version": self.policy.policy_version}
        )

    def default_seed_graph(self, task: PlanningTask) -> WorkflowGraph:
        return WorkflowGraph(
            nodes=(
                WorkflowNode(node_id="primary_1", role="analyst", model_tier="tier_1",
                             estimated_tokens=5000, estimated_latency_ms=3000, reliability=0.88),
                WorkflowNode(node_id="draft_redundant", role="analyst", model_tier="tier_1",
                             estimated_tokens=2000, estimated_latency_ms=1500, reliability=0.85, redundant=True),
            ),
            edges=(("primary_1", "draft_redundant"),),
        )

    def plan(self, task: PlanningTask, *, max_iterations: int = 40, seed_graph: Optional[WorkflowGraph] = None) -> PlanResult:
        root_graph = seed_graph or self.default_seed_graph(task)
        root_eval = evaluate_graph(root_graph, task, self.policy)
        root = _MctsNode(graph=root_graph, evaluation=root_eval)
        best_feasible: Optional[_MctsNode] = root if root_eval.feasible else None
        c_exp = self.policy.planner.exploration_constant
        min_mv = self.policy.planner.marginal_value_min_ratio
        stopped_mv = False
        iters = 0

        ordered_mutations = [m for m in GraphMutation if m != GraphMutation.STOP_MARGINAL_VALUE]

        for iters in range(1, max_iterations + 1):
            node = root
            # Selection (UCT over feasible or repairable frontier)
            while node.children:
                node = max(
                    node.children,
                    key=lambda ch: (ch.total_reward / max(1, ch.visits))
                    + c_exp * math.sqrt(math.log(max(1, node.visits) + 1) / (ch.visits + 1)),
                )

            # Expansion
            expanded: list[_MctsNode] = []
            for mut in ordered_mutations:
                cand_graph = apply_mutation(node.graph, mut)
                if cand_graph is None:
                    continue
                cand_eval = evaluate_graph(cand_graph, task, self.policy)
                child = _MctsNode(graph=cand_graph, evaluation=cand_eval, parent=node)
                expanded.append(child)

            if not expanded:
                break

            node.children = expanded
            # Pick best child: prefer feasible, else fewest hard violations
            chosen = max(expanded, key=lambda ch: (ch.evaluation.feasible, -len(ch.evaluation.hard_violations), ch.evaluation.score))
            reward = chosen.evaluation.score if chosen.evaluation.feasible else -0.5 * len(chosen.evaluation.hard_violations)

            # Backpropagation
            cur: Optional[_MctsNode] = chosen
            while cur is not None:
                cur.visits += 1
                cur.total_reward += reward
                cur = cur.parent

            if chosen.evaluation.feasible:
                if best_feasible is None:
                    best_feasible = chosen
                else:
                    delta_q = chosen.evaluation.expected_quality - best_feasible.evaluation.expected_quality
                    delta_tok = max(1, chosen.evaluation.total_tokens - best_feasible.evaluation.total_tokens)
                    mv_ratio = delta_q / (delta_tok / 10000.0) if delta_tok > 0 else delta_q
                    if chosen.evaluation.score > best_feasible.evaluation.score:
                        best_feasible = chosen
                    elif delta_q > 0 and mv_ratio < min_mv:
                        stopped_mv = True
                        break

        winner = best_feasible or root
        return PlanResult(
            selected_graph=winner.graph,
            evaluation=winner.evaluation,
            workflow_sha256=winner.graph.graph_sha256(),
            planner_variant_sha256=self.planner_variant_sha256,
            iterations_run=iters,
            stopped_by_marginal_value=stopped_mv,
        )


FIVE_CASE_MCTS_FIXTURES: tuple[PlanningTask, ...] = (
    PlanningTask(task_id="MCTS-01", task_class="credit_underwriting", impact_level="high",
                 requires_pdil_math=True, uncertainty=0.25, model_disagreement=0.10, source_quality=0.80),
    PlanningTask(task_id="MCTS-02", task_class="covenant_analysis", impact_level="medium",
                 requires_pdil_math=True, uncertainty=0.45, model_disagreement=0.15, source_quality=0.75),
    PlanningTask(task_id="MCTS-03", task_class="distressed_lme", impact_level="critical",
                 requires_pdil_math=True, uncertainty=0.55, model_disagreement=0.35, source_quality=0.70),
    PlanningTask(task_id="MCTS-04", task_class="market_summary", impact_level="low",
                 requires_pdil_math=False, uncertainty=0.05, model_disagreement=0.02, source_quality=0.95),
    PlanningTask(task_id="MCTS-05", task_class="doc_reconciliation", impact_level="medium",
                 requires_pdil_math=True, uncertainty=0.20, model_disagreement=0.10, source_quality=0.85,
                 budget=ResourceBudget(token_budget=18000, latency_deadline_ms=15000)),
)
