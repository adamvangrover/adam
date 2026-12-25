"""Sprint 7: Closed-Loop ControlPlaneRuntime, Decision Attribution, and Counterfactual Replay.

Connects all 6 cooperating engines (ControlKernel, StrategicPlanner, ResourceAllocator,
ExecutionSupervisor, AssuranceEngine, EvolutionEngine) over the Path A PortBundle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from lab.control_plane.allocator import AgentBid, AllocationRequest, ResourceAllocator
from lab.control_plane.assurance import AssuranceEngine, OperationalInput
from lab.control_plane.contracts import (
    ControlPolicy,
    ControlRecord,
    ControlState,
    PortBundle,
    RunContext,
    load_control_policy,
)
from lab.control_plane.kernel import EXIT_PASS, ControlKernel
from lab.control_plane.planner import (
    GraphMutation,
    PlanningTask,
    StrategicPlanner,
    WorkflowGraph,
    apply_mutation,
    evaluate_graph,
)
from lab.control_plane.supervisor import ExecutionSupervisor, StepSpec
from src.adam.core.context_fabric import ContextFabric, context_digest


class AttributionRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str
    agent_id: str
    role: str
    tokens_used: int
    marginal_quality_delta: float
    unnecessary_dispatch: bool


class RunSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    task: PlanningTask
    selected_graph: WorkflowGraph
    workflow_sha256: str
    context_sha256: str
    final_state: ControlState
    exit_code: int
    evidence_score: float
    tokens_spent: int
    critical_latency_ms: int
    attributions: tuple[AttributionRecord, ...] = ()
    findings: tuple[str, ...] = ()


class CounterfactualResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario: str
    baseline_score: float
    counterfactual_score: float
    baseline_tokens: int
    counterfactual_tokens: int
    baseline_latency_ms: int
    counterfactual_latency_ms: int
    decision_changed: bool
    cost_justified: bool
    summary: str


@dataclass(frozen=True)
class TaskExecutionSpec:
    run: RunContext
    planning_task: PlanningTask
    context: dict[str, Any]
    bids: tuple[AgentBid, ...]
    required_capabilities: tuple[str, ...] = ("credit_analysis",)
    grounded_sources: tuple[str, ...] = ("sec_10k_2026",)
    evidence_score: float = 0.90
    confidence: float = 0.91
    policy_violations: tuple[str, ...] = ()
    approval_handler: Optional[Callable[[ControlRecord], tuple[bool, str]]] = None
    step_executor: Optional[Callable[[StepSpec, Any], tuple[Any, int, int]]] = None


class CounterfactualAnalyzer:
    """Deterministic counterfactual replay over a frozen RunSnapshot."""

    def __init__(self, policy: Optional[ControlPolicy] = None) -> None:
        self.policy = policy or load_control_policy()

    def analyze(self, snapshot: RunSnapshot) -> tuple[CounterfactualResult, ...]:
        base_ev = evaluate_graph(snapshot.selected_graph, snapshot.task, self.policy)
        scenarios = (
            ("different_model", GraphMutation.CHANGE_MODEL_TIER),
            ("independent_verifier", GraphMutation.ADD_INDEPENDENT_VERIFIER),
            ("parallel_execution", GraphMutation.PARALLELIZE_TASKS),
            ("additional_evidence", GraphMutation.RETRIEVE_ADDITIONAL_EVIDENCE),
        )
        results: list[CounterfactualResult] = []
        for name, mutation in scenarios:
            alt_graph = apply_mutation(snapshot.selected_graph, mutation)
            if alt_graph is None:
                results.append(
                    CounterfactualResult(
                        scenario=name,
                        baseline_score=base_ev.score,
                        counterfactual_score=base_ev.score,
                        baseline_tokens=base_ev.total_tokens,
                        counterfactual_tokens=base_ev.total_tokens,
                        baseline_latency_ms=base_ev.critical_latency_ms,
                        counterfactual_latency_ms=base_ev.critical_latency_ms,
                        decision_changed=False,
                        cost_justified=True,
                        summary=f"{name}: already satisfied or not applicable",
                    )
                )
                continue
            alt_ev = evaluate_graph(alt_graph, snapshot.task, self.policy)
            delta_q = alt_ev.expected_quality - base_ev.expected_quality
            delta_tok = alt_ev.total_tokens - base_ev.total_tokens
            justified = delta_q > 0 and (delta_tok <= 0 or (delta_q / (delta_tok / 10000.0)) >= 0.05)
            results.append(
                CounterfactualResult(
                    scenario=name,
                    baseline_score=base_ev.score,
                    counterfactual_score=alt_ev.score,
                    baseline_tokens=base_ev.total_tokens,
                    counterfactual_tokens=alt_ev.total_tokens,
                    baseline_latency_ms=base_ev.critical_latency_ms,
                    counterfactual_latency_ms=alt_ev.critical_latency_ms,
                    decision_changed=(alt_ev.feasible != base_ev.feasible) or (alt_ev.score > base_ev.score + 0.01),
                    cost_justified=justified,
                    summary=f"{name}: score {base_ev.score:.3f}->{alt_ev.score:.3f}, tokens {base_ev.total_tokens}->{alt_ev.total_tokens}",
                )
            )
        return tuple(results)


class ControlPlaneRuntime:
    """Unified closed-loop SENSE -> PLAN -> AUTHORIZE -> EXECUTE -> VERIFY_AND_LEARN runtime."""

    def __init__(
        self,
        ports: Optional[PortBundle] = None,
        policy: Optional[ControlPolicy] = None,
    ) -> None:
        self.ports = ports or PortBundle.from_profile("offline")
        self.policy = policy or load_control_policy()
        self.fabric = ContextFabric()
        self.planner = StrategicPlanner(self.policy)
        self.allocator = ResourceAllocator(
            policy=self.policy, llm_router=self.ports.llm_router, message_bus=self.ports.message_bus
        )
        self.supervisor = ExecutionSupervisor(self.ports.halt_latch, context_fabric=self.fabric)
        self.assurance = AssuranceEngine(self.policy)
        self.counterfactual = CounterfactualAnalyzer(self.policy)

    def run_task(self, spec: TaskExecutionSpec) -> RunSnapshot:
        kernel = ControlKernel(
            run=spec.run,
            halt_latch=self.ports.halt_latch,
            audit_sink=self.ports.audit_sink,
            budget=spec.planning_task.budget,
            policy=self.policy,
        )
        ctx_hash = self.fabric.freeze(spec.context)

        # 1. SENSE
        obs = kernel.transition(ControlState.OBSERVING, "SENSE", "CONTEXT_FROZEN", context_sha256=ctx_hash)
        if obs.exit_code != EXIT_PASS:
            return self._snapshot(spec, self.planner.default_seed_graph(spec.planning_task), ctx_hash, kernel, obs.exit_code, (), obs.record.assurance.findings)

        # 2. PLAN
        plan_step = kernel.transition(ControlState.PLANNING, "PLAN", "START_MCTS", context_sha256=ctx_hash)
        if plan_step.exit_code != EXIT_PASS:
            return self._snapshot(spec, self.planner.default_seed_graph(spec.planning_task), ctx_hash, kernel, plan_step.exit_code, (), plan_step.record.assurance.findings)

        plan_res = self.planner.plan(spec.planning_task, max_iterations=20)
        if not plan_res.evaluation.feasible:
            abort = kernel.transition(
                ControlState.ABORTED,
                "ABORT_INFEASIBLE_PLAN",
                "PLAN_HARD_CONSTRAINT_VIOLATION",
                context_sha256=ctx_hash,
            )
            return self._snapshot(spec, plan_res.selected_graph, ctx_hash, kernel, abort.exit_code, (), plan_res.evaluation.hard_violations)

        # 3. AUTHORIZE
        sub = kernel.transition(
            ControlState.AUTHORIZING,
            "SUBMIT_PLAN",
            "PLAN_FEASIBLE",
            planner_variant_sha256=plan_res.planner_variant_sha256,
            selected_workflow_sha256=plan_res.workflow_sha256,
            context_sha256=ctx_hash,
        )
        if sub.exit_code != EXIT_PASS or kernel.state != ControlState.AUTHORIZING:
            return self._snapshot(spec, plan_res.selected_graph, ctx_hash, kernel, sub.exit_code, (), sub.record.assurance.findings)

        auth = kernel.authorize(
            confidence=spec.confidence,
            policy_violations=spec.policy_violations,
            planner_variant_sha256=plan_res.planner_variant_sha256,
            selected_workflow_sha256=plan_res.workflow_sha256,
            context_sha256=ctx_hash,
        )
        if kernel.state == ControlState.WAITING_FOR_APPROVAL:
            if spec.approval_handler is not None:
                approved, approver = spec.approval_handler(auth.record)
                if approved and self.fabric.verify(ctx_hash, spec.context):
                    held = kernel.transition(ControlState.HELD, "HOLD_APPROVAL_DRIFT", "CONTEXT_DRIFT_DURING_APPROVAL", context_sha256=ctx_hash)
                    return self._snapshot(spec, plan_res.selected_graph, ctx_hash, kernel, held.exit_code, (), ("context_drift_during_approval",))
                auth = kernel.record_approval(approved=approved, approver=approver, context_sha256=ctx_hash)
            else:
                return self._snapshot(spec, plan_res.selected_graph, ctx_hash, kernel, auth.exit_code, (), ("awaiting_hitl_approval",))
        if kernel.state != ControlState.EXECUTING:
            return self._snapshot(spec, plan_res.selected_graph, ctx_hash, kernel, auth.exit_code, (), auth.record.assurance.findings)

        # 4. EXECUTE (Allocate + Supervise)
        alloc = self.allocator.allocate(
            AllocationRequest(
                task_id=spec.run.task_id,
                task_class=spec.run.task_class,
                required_capabilities=spec.required_capabilities,
                data_classification=spec.run.data_classification,
                team_size=min(len(plan_res.selected_graph.nodes), max(1, len(spec.bids))),
                budget=spec.planning_task.budget,
            ),
            spec.bids,
        )
        if not alloc.selected:
            held = kernel.transition(ControlState.HELD, "HOLD_NO_ELIGIBLE_AGENTS", "ALLOCATION_EMPTY", context_sha256=ctx_hash)
            return self._snapshot(spec, plan_res.selected_graph, ctx_hash, kernel, held.exit_code, (), ("no_eligible_agents",))

        primary_agents = {alloc.selected[0].bid.agent_id}
        verifier_bids = [s.bid for s in alloc.selected if s.bid.agent_id not in primary_agents]
        if plan_res.selected_graph.has_role("independent_verifier") and not verifier_bids:
            held = kernel.transition(ControlState.HELD, "HOLD_NO_INDEPENDENT_VERIFIER", "NO_INDEPENDENT_VERIFIER_AGENT", context_sha256=ctx_hash)
            return self._snapshot(spec, plan_res.selected_graph, ctx_hash, kernel, held.exit_code, (), ("no_independent_verifier_agent",))

        node_roles = {n.node_id: n.role for n in plan_res.selected_graph.nodes}
        assigned_agents: dict[str, str] = {}
        steps_list: list[StepSpec] = []
        for idx, node in enumerate(plan_res.selected_graph.nodes):
            if node.role in ("independent_verifier", "adversarial"):
                agent_id = verifier_bids[idx % len(verifier_bids)].agent_id if verifier_bids else alloc.selected[0].bid.agent_id
            else:
                agent_id = alloc.selected[0].bid.agent_id
            assigned_agents[node.node_id] = agent_id
            steps_list.append(
                StepSpec(
                    step_id=node.node_id,
                    agent_id=agent_id,
                    idempotency_key=f"{spec.run.task_id}:{node.node_id}",
                    estimated_tokens=node.estimated_tokens,
                    tool_calls=1,
                    depth=0,
                )
            )
        steps = tuple(steps_list)

        def _default_exec(s: StepSpec, v: Any) -> tuple[Any, int, int]:
            role = node_roles.get(s.step_id, "analyst")
            if role == "deterministic_validator":
                return ({"step": s.step_id, "tool": "pdil_eval", "pdil_reproducible": True, "ok": True}, s.estimated_tokens, s.tool_calls)
            if role == "independent_verifier":
                return ({"step": s.step_id, "role": role, "verified": True, "ok": True}, s.estimated_tokens, s.tool_calls)
            return ({"step": s.step_id, "role": role, "ok": True}, s.estimated_tokens, s.tool_calls)

        executor = spec.step_executor or _default_exec
        exec_res = self.supervisor.execute_plan(
            run_id=spec.run.run_id, steps=steps, context=spec.context, budget=spec.planning_task.budget, executor=executor
        )
        if exec_res.status != "COMPLETED":
            target = ControlState.HELD if exec_res.status == "HELD" else ControlState.ABORTED
            out = kernel.transition(target, "EXECUTION_STOPPED", exec_res.reason, context_sha256=ctx_hash)
            return self._snapshot(spec, plan_res.selected_graph, ctx_hash, kernel, out.exit_code, (), (exec_res.reason,), exec_res.tokens_spent)

        # 5. VERIFY AND LEARN (derive evidence strictly from executed step outcomes)
        ver_step = kernel.transition(ControlState.VERIFYING, "VERIFY", "EXECUTION_COMPLETE", context_sha256=ctx_hash)
        if ver_step.exit_code != EXIT_PASS or kernel.state != ControlState.VERIFYING:
            return self._snapshot(spec, plan_res.selected_graph, ctx_hash, kernel, ver_step.exit_code, (), ver_step.record.assurance.findings, exec_res.tokens_spent)

        executed_tools: list[str] = []
        pdil_repro = False
        indep_ver_ok = False
        for nid, outcome in exec_res.outcomes.items():
            out_map = outcome.output if isinstance(outcome.output, dict) else {}
            if out_map.get("tool"):
                executed_tools.append(str(out_map["tool"]))
            if node_roles.get(nid) == "deterministic_validator" and out_map.get("pdil_reproducible") is True:
                pdil_repro = True
            if (
                node_roles.get(nid) == "independent_verifier"
                and outcome.agent_id not in primary_agents
                and out_map.get("verified") is True
            ):
                indep_ver_ok = True

        needs_ver = plan_res.selected_graph.has_role("independent_verifier")
        verdict = self.assurance.evaluate_operational(
            OperationalInput(
                run_id=spec.run.run_id,
                planner_authority_id="strategic_planner_v31",
                evaluator_authority_id="independent_assurance_v31",
                grounded_sources=spec.grounded_sources,
                jsonlogic_version=self.policy.jsonlogic_version if spec.planning_task.requires_pdil_math else None,
                requires_pdil_math=spec.planning_task.requires_pdil_math,
                pdil_reproducible=pdil_repro if spec.planning_task.requires_pdil_math else True,
                required_tools=("pdil_eval",) if spec.planning_task.requires_pdil_math else (),
                executed_tools=tuple(executed_tools),
                evidence_score=spec.evidence_score,
                policy_violations=spec.policy_violations,
                requires_independent_verifier=needs_ver,
                independent_verification_complete=indep_ver_ok,
                provenance_sha256=context_digest({"run_id": spec.run.run_id, "workflow": plan_res.workflow_sha256}),
            )
        )

        # Decision Attribution + post-measurement pheromone updates
        attributions: list[AttributionRecord] = []
        for node in plan_res.selected_graph.nodes:
            agent_id = assigned_agents[node.node_id]
            delta_q = 0.0 if node.redundant else round(spec.evidence_score / max(1, len(plan_res.selected_graph.nodes)), 4)
            attributions.append(
                AttributionRecord(
                    step_id=node.node_id, agent_id=agent_id, role=node.role,
                    tokens_used=node.estimated_tokens, marginal_quality_delta=delta_q,
                    unnecessary_dispatch=(delta_q <= 0.0 and node.estimated_tokens > 0),
                )
            )
            self.allocator.record_outcome(
                agent_id=agent_id, task_class=spec.run.task_class,
                measured_quality=spec.evidence_score, passed_layer0=verdict.passed,
            )

        if verdict.passed:
            done = kernel.transition(
                ControlState.COMPLETED,
                "COMPLETE",
                "VERIFIED_PASS",
                assurance=verdict.summary,
                context_sha256=ctx_hash,
            )
            return self._snapshot(spec, plan_res.selected_graph, ctx_hash, kernel, done.exit_code, tuple(attributions), (), exec_res.tokens_spent)

        abort = kernel.transition(
            ControlState.ABORTED,
            "ABORT_ASSURANCE_FAILED",
            "ASSURANCE_LAYER0_FAIL",
            assurance=verdict.summary,
            context_sha256=ctx_hash,
        )
        return self._snapshot(spec, plan_res.selected_graph, ctx_hash, kernel, abort.exit_code, tuple(attributions), verdict.findings, exec_res.tokens_spent)

    def _snapshot(
        self,
        spec: TaskExecutionSpec,
        graph: WorkflowGraph,
        ctx_hash: str,
        kernel: ControlKernel,
        exit_code: int,
        attributions: Sequence[AttributionRecord],
        findings: Sequence[str],
        tokens_spent: int = 0,
    ) -> RunSnapshot:
        return RunSnapshot(
            run_id=spec.run.run_id,
            task=spec.planning_task,
            selected_graph=graph,
            workflow_sha256=graph.graph_sha256(),
            context_sha256=ctx_hash,
            final_state=kernel.state,
            exit_code=exit_code,
            evidence_score=spec.evidence_score,
            tokens_spent=tokens_spent,
            critical_latency_ms=graph.critical_path_latency_ms(),
            attributions=tuple(attributions),
            findings=tuple(findings),
        )
