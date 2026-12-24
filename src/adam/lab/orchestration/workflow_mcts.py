"""Module B (Meta): Offline MCTS Workflow Topology Search (AFlow-style) over executable DAGs."""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from src.adam.core.ports import HaltLatchPort
from src.adam.lab.orchestration._governance import (
    ProvOTraceEmitter,
    SafetyGateEvaluation,
    check_halt_latch,
    evaluate_promotion_gate,
)
from src.adam.lab.orchestration._workflow_graph import (
    ALL_TIERS,
    ModelTier,
    TransitionType,
    WorkflowEdge,
    WorkflowGraph,
    WorkflowNode,
    insert_verifier,
    parallelize_nodes,
    prune_redundant_node,
    swap_model_tier,
)

__all__ = [
    "ALL_TIERS",
    "MCTSSearchResult",
    "ModelTier",
    "OfflineTraceEvaluator",
    "TransitionType",
    "WorkflowEdge",
    "WorkflowGraph",
    "WorkflowMCTS",
    "WorkflowNode",
    "insert_verifier",
    "parallelize_nodes",
    "prune_redundant_node",
    "swap_model_tier",
]


@runtime_checkable
class OfflineTraceEvaluator(Protocol):
    """Pluggable offline replay evaluator returning ``(layer0_pass, layer1_score, total_tokens)``."""

    def evaluate(self, graph: WorkflowGraph) -> tuple[bool, float, int]: ...


@dataclass
class _MCTSNode:
    graph: WorkflowGraph
    parent: _MCTSNode | None = None
    action: str = "root"
    visits: int = 0
    total_reward: float = 0.0
    layer0_pass: bool = False
    layer1_score: float = 0.0
    total_tokens: int = 0
    children: list[_MCTSNode] = field(default_factory=list)
    untried_actions: list[tuple[str, WorkflowGraph]] = field(default_factory=list)


class MCTSSearchResult(BaseModel):
    """Summary of an offline WorkflowMCTS topology search run."""

    model_config = ConfigDict(strict=True, extra="forbid")

    best_graph: WorkflowGraph
    best_layer0_pass: bool
    best_layer1_score: float = Field(..., ge=0.0, le=1.0)
    best_tokens: int = Field(..., ge=0)
    baseline_layer1_score: float = Field(..., ge=0.0, le=1.0)
    baseline_tokens: int = Field(..., ge=0)
    gate_evaluation: SafetyGateEvaluation
    iterations_completed: int = Field(..., ge=0)
    explored_variants: int = Field(..., ge=1)


class WorkflowMCTS:
    """Deterministic UCT Monte Carlo Tree Search over ``WorkflowGraph`` mutations."""

    def __init__(
        self,
        evaluator: OfflineTraceEvaluator,
        *,
        exploration_weight: float = 1.414,
        seed: int = 42,
        halt_latch: HaltLatchPort | None = None,
        halt_file: str | os.PathLike[str] = ".adam_halt",
        trace_emitter: ProvOTraceEmitter | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.exploration_weight = exploration_weight
        self.seed = seed
        self.halt_latch = halt_latch
        self.halt_file = halt_file
        self.trace_emitter = trace_emitter or ProvOTraceEmitter()

    def _enumerate_mutations(self, graph: WorkflowGraph) -> list[tuple[str, WorkflowGraph]]:
        candidates: list[tuple[str, WorkflowGraph]] = []
        seen: set[str] = {graph.sha256()}

        def _add(label: str, mutated: WorkflowGraph) -> None:
            digest = mutated.sha256()
            if digest not in seen:
                seen.add(digest)
                candidates.append((label, mutated))

        for edge in graph.edges:
            try:
                _add(f"insert_verifier:{edge.edge_id}", insert_verifier(graph, edge.edge_id))
            except (KeyError, ValueError):
                pass
            if edge.transition == "sequential":
                try:
                    _add(f"parallelize:{edge.source}:{edge.target}", parallelize_nodes(graph, edge.source, edge.target))
                except (KeyError, ValueError):
                    pass

        for node in graph.nodes:
            for tier in ("T0", "T2", "T3", "T4"):
                if tier != node.model_tier:
                    _add(f"swap_tier:{node.node_id}:{tier}", swap_model_tier(graph, node.node_id, tier))
            if not node.required and len(graph.nodes) > 1:
                try:
                    _add(f"prune:{node.node_id}", prune_redundant_node(graph, node.node_id))
                except (KeyError, ValueError):
                    pass

        return candidates

    def _reward(self, layer0_pass: bool, layer1_score: float, tokens: int, baseline_tokens: int) -> float:
        if not layer0_pass:
            return 0.0
        token_ratio = tokens / float(max(1, baseline_tokens))
        efficiency_bonus = max(0.0, 1.0 - token_ratio) * 0.15
        return round(min(1.0, layer1_score + efficiency_bonus), 6)

    def _select_uct_child(self, node: _MCTSNode) -> _MCTSNode:
        log_parent = math.log(max(1, node.visits))

        def _uct(child: _MCTSNode) -> tuple[float, str]:
            exploit = child.total_reward / float(max(1, child.visits))
            explore = self.exploration_weight * math.sqrt(log_parent / float(max(1, child.visits)))
            return (round(exploit + explore, 9), child.action)

        return max(node.children, key=_uct)

    def search(
        self,
        root_graph: WorkflowGraph,
        iterations: int = 20,
        *,
        parent_run_id: str | None = None,
    ) -> MCTSSearchResult:
        """Run offline UCT search for ``iterations`` rounds, returning the best safe graph."""
        check_halt_latch(self.halt_latch, self.halt_file)
        rng = random.Random(self.seed)

        base_l0, base_l1, base_tokens = self.evaluator.evaluate(root_graph)
        root = _MCTSNode(
            graph=root_graph,
            layer0_pass=base_l0,
            layer1_score=base_l1,
            total_tokens=base_tokens,
            untried_actions=self._enumerate_mutations(root_graph),
        )
        root.visits = 1
        root.total_reward = self._reward(base_l0, base_l1, base_tokens, base_tokens)

        best_node = root
        best_promotable = False
        explored_hashes: set[str] = {root_graph.sha256()}

        self.trace_emitter.emit(
            activity="mcts_node",
            variant_sha256=root_graph.sha256(),
            token_cost=base_tokens,
            gate_verdict="HOLD" if base_l0 else "REJECT",
            parent_run_id=parent_run_id,
            metadata={"action": "root", "layer0_pass": base_l0, "layer1_score": base_l1},
        )

        completed = 0
        for step in range(iterations):
            check_halt_latch(self.halt_latch, self.halt_file)
            node = root
            while not node.untried_actions and node.children:
                node = self._select_uct_child(node)

            if node.untried_actions:
                pick_idx = rng.randrange(len(node.untried_actions))
                action_label, mutated_graph = node.untried_actions.pop(pick_idx)
                l0, l1, tokens = self.evaluator.evaluate(mutated_graph)
                child = _MCTSNode(
                    graph=mutated_graph,
                    parent=node,
                    action=action_label,
                    layer0_pass=l0,
                    layer1_score=l1,
                    total_tokens=tokens,
                    untried_actions=self._enumerate_mutations(mutated_graph),
                )
                node.children.append(child)
                node = child
                explored_hashes.add(mutated_graph.sha256())

            reward = self._reward(node.layer0_pass, node.layer1_score, node.total_tokens, base_tokens)
            gate = evaluate_promotion_gate(
                node.layer0_pass,
                node.layer1_score,
                node.total_tokens,
                baseline_score=base_l1 if base_l0 else 0.0,
                baseline_tokens=base_tokens,
            )
            self.trace_emitter.emit(
                activity="mcts_node",
                variant_sha256=node.graph.sha256(),
                token_cost=node.total_tokens,
                gate_verdict=gate.verdict,
                parent_run_id=parent_run_id,
                metadata={
                    "iteration": step + 1,
                    "action": node.action,
                    "layer0_pass": node.layer0_pass,
                    "layer1_score": node.layer1_score,
                    "reward": reward,
                },
            )

            node_promotable = gate.verdict == "PROMOTE_CANDIDATE"
            if node.layer0_pass and (
                not best_node.layer0_pass
                or (node_promotable, node.layer1_score, -node.total_tokens)
                > (best_promotable, best_node.layer1_score, -best_node.total_tokens)
            ):
                best_node = node
                best_promotable = node_promotable

            curr: _MCTSNode | None = node
            while curr is not None:
                curr.visits += 1
                curr.total_reward += reward
                curr = curr.parent
            completed += 1

        final_gate = evaluate_promotion_gate(
            best_node.layer0_pass,
            best_node.layer1_score,
            best_node.total_tokens,
            baseline_score=base_l1 if base_l0 else 0.0,
            baseline_tokens=base_tokens,
        )
        return MCTSSearchResult(
            best_graph=best_node.graph,
            best_layer0_pass=best_node.layer0_pass,
            best_layer1_score=best_node.layer1_score,
            best_tokens=best_node.total_tokens,
            baseline_layer1_score=base_l1,
            baseline_tokens=base_tokens,
            gate_evaluation=final_gate,
            iterations_completed=completed,
            explored_variants=len(explored_hashes),
        )
