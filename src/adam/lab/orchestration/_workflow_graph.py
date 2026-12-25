"""Serializable Pydantic DAG schema and atomic mutation operators for ``workflow_mcts``."""

from __future__ import annotations

from collections import deque
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.adam.lab.orchestration._governance import canonical_sha256

ModelTier = Literal["T0", "T1", "T1-P", "T2", "T3", "T4"]
TransitionType = Literal["sequential", "parallel", "conditional"]
ALL_TIERS: tuple[ModelTier, ...] = ("T0", "T1", "T1-P", "T2", "T3", "T4")


class WorkflowNode(BaseModel):
    """Agent or verifier role node in a serializable workflow DAG."""

    model_config = ConfigDict(strict=True, extra="forbid")

    node_id: str = Field(..., min_length=1)
    role: str = Field(..., min_length=1)
    model_tier: ModelTier = "T2"
    is_verifier: bool = False
    parallel_group: str | None = None
    required: bool = False


class WorkflowEdge(BaseModel):
    """Directed transition between two workflow nodes."""

    model_config = ConfigDict(strict=True, extra="forbid")

    edge_id: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    transition: TransitionType = "sequential"
    condition: str | None = None


class WorkflowGraph(BaseModel):
    """Serializable Pydantic DAG representing an agentic workflow topology."""

    model_config = ConfigDict(strict=True, extra="forbid")

    graph_id: str = Field(..., min_length=1)
    nodes: list[WorkflowNode] = Field(..., min_length=1)
    edges: list[WorkflowEdge] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_dag(self) -> WorkflowGraph:
        node_ids = [n.node_id for n in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("Duplicate node_id in WorkflowGraph")
        id_set = set(node_ids)

        edge_ids = [e.edge_id for e in self.edges]
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("Duplicate edge_id in WorkflowGraph")

        indegree: dict[str, int] = {nid: 0 for nid in node_ids}
        adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
        for edge in self.edges:
            if edge.source not in id_set or edge.target not in id_set:
                raise ValueError(f"Edge {edge.edge_id} references unknown node")
            if edge.source == edge.target:
                raise ValueError(f"Self-loop detected on node {edge.source}")
            adj[edge.source].append(edge.target)
            indegree[edge.target] += 1

        queue = deque(nid for nid, deg in indegree.items() if deg == 0)
        visited = 0
        while queue:
            curr = queue.popleft()
            visited += 1
            for nxt in adj[curr]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if visited != len(node_ids):
            raise ValueError("WorkflowGraph contains a cycle")
        return self

    def sha256(self) -> str:
        """Deterministic content hash of the graph structure (ignoring graph_id)."""
        payload = {
            "nodes": sorted((n.model_dump(mode="json") for n in self.nodes), key=lambda d: d["node_id"]),
            "edges": sorted((e.model_dump(mode="json") for e in self.edges), key=lambda d: d["edge_id"]),
        }
        return canonical_sha256(payload)


def insert_verifier(graph: WorkflowGraph, edge_id: str, verifier_tier: ModelTier = "T2") -> WorkflowGraph:
    """Atomic mutation 1: insert a verifier node splitting ``edge_id``."""
    target_edge = next((e for e in graph.edges if e.edge_id == edge_id), None)
    if target_edge is None:
        raise KeyError(f"Unknown edge_id: {edge_id}")

    existing_ids = {n.node_id for n in graph.nodes}
    idx = 1
    while f"verifier_{target_edge.source}_{idx}" in existing_ids:
        idx += 1
    verifier_id = f"verifier_{target_edge.source}_{idx}"

    new_node = WorkflowNode(node_id=verifier_id, role="verifier", model_tier=verifier_tier, is_verifier=True)
    new_edges = [e for e in graph.edges if e.edge_id != edge_id]
    new_edges.append(
        WorkflowEdge(
            edge_id=f"{edge_id}_in",
            source=target_edge.source,
            target=verifier_id,
            transition=target_edge.transition,
            condition=target_edge.condition,
        )
    )
    new_edges.append(
        WorkflowEdge(
            edge_id=f"{edge_id}_out",
            source=verifier_id,
            target=target_edge.target,
            transition="conditional",
            condition="layer0_pass",
        )
    )
    return WorkflowGraph(
        graph_id=f"{graph.graph_id}:ver:{verifier_id}",
        nodes=[*graph.nodes, new_node],
        edges=new_edges,
    )


def _merge_edge(edges: list[WorkflowEdge], candidate: WorkflowEdge) -> None:
    """Insert ``candidate``, preserving distinct conditional routes and letting unconditional routes supersede them."""
    same_pair = [e for e in edges if e.source == candidate.source and e.target == candidate.target]
    if candidate.transition != "conditional":
        if any(e.transition != "conditional" for e in same_pair):
            return
        edges[:] = [
            e
            for e in edges
            if not (e.source == candidate.source and e.target == candidate.target and e.transition == "conditional")
        ]
    elif any(e.transition != "conditional" or e.condition == candidate.condition for e in same_pair):
        return
    existing_ids = {e.edge_id for e in edges}
    edge_id = candidate.edge_id
    if edge_id in existing_ids:
        suffix = 2
        while f"{edge_id}_{suffix}" in existing_ids:
            suffix += 1
        candidate = candidate.model_copy(update={"edge_id": f"{edge_id}_{suffix}"})
    edges.append(candidate)


def parallelize_nodes(graph: WorkflowGraph, node_a: str, node_b: str) -> WorkflowGraph:
    """Atomic mutation 2: mark ``node_a`` and ``node_b`` as parallel and drop direct sequential link."""
    if node_a == node_b:
        raise ValueError("Cannot parallelize a node with itself")
    node_map = {n.node_id: n for n in graph.nodes}
    if node_a not in node_map or node_b not in node_map:
        raise KeyError(f"Unknown node(s): {node_a}, {node_b}")

    if node_map[node_a].is_verifier or node_map[node_b].is_verifier:
        raise ValueError("Cannot parallelize a verifier node")

    group_id = f"par_{min(node_a, node_b)}_{max(node_a, node_b)}"
    updated_nodes = [
        n.model_copy(update={"parallel_group": group_id}) if n.node_id in (node_a, node_b) else n
        for n in graph.nodes
    ]
    incoming_a = [e for e in graph.edges if e.target == node_a]
    outgoing_b = [e for e in graph.edges if e.source == node_b]

    updated_edges: list[WorkflowEdge] = []
    for edge in graph.edges:
        if (edge.source == node_a and edge.target == node_b) or (edge.source == node_b and edge.target == node_a):
            if edge.transition == "conditional":
                raise ValueError(f"Cannot parallelize across conditional edge {edge.edge_id}")
            continue
        if edge.transition == "conditional":
            _merge_edge(updated_edges, edge)
        else:
            transition: TransitionType = "parallel" if edge.target in (node_a, node_b) else edge.transition
            _merge_edge(updated_edges, edge.model_copy(update={"transition": transition}))

    for in_edge in incoming_a:
        src = in_edge.source
        if src != node_b:
            tr: TransitionType = "conditional" if in_edge.transition == "conditional" else "parallel"
            _merge_edge(
                updated_edges,
                WorkflowEdge(
                    edge_id=f"par_{src}_{node_b}",
                    source=src,
                    target=node_b,
                    transition=tr,
                    condition=in_edge.condition,
                ),
            )
    for out_edge in outgoing_b:
        dst = out_edge.target
        if dst != node_a:
            tr_out: TransitionType = "conditional" if out_edge.transition == "conditional" else "parallel"
            _merge_edge(
                updated_edges,
                WorkflowEdge(
                    edge_id=f"par_{node_a}_{dst}",
                    source=node_a,
                    target=dst,
                    transition=tr_out,
                    condition=out_edge.condition,
                ),
            )

    return WorkflowGraph(graph_id=f"{graph.graph_id}:par:{group_id}", nodes=updated_nodes, edges=updated_edges)


def swap_model_tier(graph: WorkflowGraph, node_id: str, target_tier: ModelTier) -> WorkflowGraph:
    """Atomic mutation 3: switch ``node_id`` to ``target_tier``."""
    if not any(n.node_id == node_id for n in graph.nodes):
        raise KeyError(f"Unknown node_id: {node_id}")
    updated_nodes = [
        n.model_copy(update={"model_tier": target_tier}) if n.node_id == node_id else n
        for n in graph.nodes
    ]
    return WorkflowGraph(
        graph_id=f"{graph.graph_id}:tier:{node_id}:{target_tier}",
        nodes=updated_nodes,
        edges=list(graph.edges),
    )


def prune_redundant_node(graph: WorkflowGraph, node_id: str) -> WorkflowGraph:
    """Atomic mutation 4: remove a non-required node and reconnect its predecessors to successors."""
    target = next((n for n in graph.nodes if n.node_id == node_id), None)
    if target is None:
        raise KeyError(f"Unknown node_id: {node_id}")
    if target.required or len(graph.nodes) <= 1:
        raise ValueError(f"Node {node_id} cannot be pruned")

    in_edges = [e for e in graph.edges if e.target == node_id]
    out_edges = [e for e in graph.edges if e.source == node_id]
    kept_nodes = [n for n in graph.nodes if n.node_id != node_id]
    kept_edges = [e for e in graph.edges if e.source != node_id and e.target != node_id]

    for in_edge in in_edges:
        for out_edge in out_edges:
            src, dst = in_edge.source, out_edge.target
            if src == dst:
                continue
            is_cond = in_edge.transition == "conditional" or out_edge.transition == "conditional"
            cond_parts = [c for c in (in_edge.condition, out_edge.condition) if c]
            combined_cond = " and ".join(cond_parts) if cond_parts else None
            _merge_edge(
                kept_edges,
                WorkflowEdge(
                    edge_id=f"bridge_{src}_{dst}",
                    source=src,
                    target=dst,
                    transition="conditional" if is_cond else "sequential",
                    condition=combined_cond if is_cond else None,
                ),
            )

    return WorkflowGraph(graph_id=f"{graph.graph_id}:prune:{node_id}", nodes=kept_nodes, edges=kept_edges)
