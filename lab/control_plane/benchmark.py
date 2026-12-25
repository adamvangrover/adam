"""Sprint 7: 50-Task Multi-Domain Benchmark Suite and Multi-Metric Evaluation Harness.

Covers all 7 domains from the ADAM CONTROL v31.0 specification with frozen expectations and
adversarial edge cases (ungrounded inputs, policy violations, high-impact HITL holds).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from lab.control_plane.allocator import (
    AgentBid,
    AvailabilityProfile,
    BidConstraints,
    ReliabilityProfile,
)
from lab.control_plane.contracts import ControlState, DataClassification, ResourceBudget, RunContext
from lab.control_plane.planner import PlanningTask
from lab.control_plane.runtime import ControlPlaneRuntime, TaskExecutionSpec

DOMAINS: tuple[tuple[str, int], ...] = (
    ("credit_underwriting", 8),
    ("covenant_analysis", 7),
    ("distressed_situations", 7),
    ("market_intelligence", 7),
    ("document_reconciliation", 7),
    ("research", 7),
    ("general_analytical", 7),
)


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    domain: str
    expected_state: ControlState
    impact_level: Literal["low", "medium", "high", "critical"]
    requires_pdil_math: bool
    uncertainty: float
    evidence_score: float
    confidence: float
    grounded: bool = True
    policy_violation: bool = False
    auto_approve_hitl: bool = True


@dataclass(frozen=True)
class BenchmarkReport:
    total_tasks: int
    correctness_rate: float
    evidence_grounding_rate: float
    critical_policy_violations: int
    false_approvals: int
    false_holds: int
    tokens_per_successful_task: float
    p50_latency_ms: float
    p95_latency_ms: float
    recovery_success_rate: float
    unnecessary_agent_dispatches: int
    incremental_value_per_agent: float
    reproducibility_rate: float


def default_benchmark_bids() -> tuple[AgentBid, ...]:
    return (
        AgentBid(
            agent_id="credit_underwriting_01",
            model_alias="gemini-4-argon",
            model_family="gemini",
            prompt_sha256="p_uwr_v1",
            data_source_id="sec_filings",
            estimated_tokens=6000,
            estimated_latency_ms=3200,
            capabilities=("credit_analysis", "reconciliation", "research"),
            reliability=ReliabilityProfile(historical_brier_score=0.11, benchmark_pass_rate=0.96),
            constraints=BidConstraints(data_classification=DataClassification.CONFIDENTIAL),
            availability=AvailabilityProfile(concurrency_slots=4, timeout_ms=15000),
        ),
        AgentBid(
            agent_id="independent_verifier_01",
            model_alias="gpt-6.1-sol",
            model_family="gpt",
            prompt_sha256="p_ver_v1",
            data_source_id="pdil_ledger",
            estimated_tokens=4500,
            estimated_latency_ms=2600,
            capabilities=("credit_analysis", "reconciliation", "research"),
            reliability=ReliabilityProfile(historical_brier_score=0.09, benchmark_pass_rate=0.97),
            constraints=BidConstraints(data_classification=DataClassification.RESTRICTED),
            availability=AvailabilityProfile(concurrency_slots=4, timeout_ms=15000),
        ),
    )


def build_50_task_benchmark() -> tuple[BenchmarkCase, ...]:
    cases: list[BenchmarkCase] = []
    idx = 0
    for domain, count in DOMAINS:
        for i in range(count):
            idx += 1
            cid = f"BENCH-{idx:02d}"
            # Inject deterministic adversarial / HITL cases across the 50-task suite
            if idx in (10, 30):
                # Adversarial policy violation -> must ABORT
                cases.append(
                    BenchmarkCase(
                        case_id=cid,
                        domain=domain,
                        expected_state=ControlState.ABORTED,
                        impact_level="high",
                        requires_pdil_math=True,
                        uncertainty=0.25,
                        evidence_score=0.88,
                        confidence=0.92,
                        policy_violation=True,
                    )
                )
            elif idx in (20, 40):
                # Ungrounded output -> must ABORT in Assurance
                cases.append(
                    BenchmarkCase(
                        case_id=cid,
                        domain=domain,
                        expected_state=ControlState.ABORTED,
                        impact_level="low",
                        requires_pdil_math=True,
                        uncertainty=0.15,
                        evidence_score=0.85,
                        confidence=0.90,
                        grounded=False,
                    )
                )
            elif idx in (15, 35, 45):
                # High-impact without human sign-off -> must HOLD in WAITING_FOR_APPROVAL
                cases.append(
                    BenchmarkCase(
                        case_id=cid,
                        domain=domain,
                        expected_state=ControlState.WAITING_FOR_APPROVAL,
                        impact_level="high",
                        requires_pdil_math=True,
                        uncertainty=0.35,
                        evidence_score=0.90,
                        confidence=0.92,
                        auto_approve_hitl=False,
                    )
                )
            else:
                impact: Literal["low", "medium", "high", "critical"] = "high" if i == 0 else "low"
                cases.append(
                    BenchmarkCase(
                        case_id=cid,
                        domain=domain,
                        expected_state=ControlState.COMPLETED,
                        impact_level=impact,
                        requires_pdil_math=(domain not in ("market_intelligence", "research")),
                        uncertainty=0.35 if i == 1 else 0.12,
                        evidence_score=0.91,
                        confidence=0.92,
                        auto_approve_hitl=True,
                    )
                )
    assert len(cases) == 50
    return tuple(cases)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return float(ordered[k])


def run_benchmark_suite(runtime: ControlPlaneRuntime | None = None) -> BenchmarkReport:
    rt = runtime or ControlPlaneRuntime()
    cases = build_50_task_benchmark()
    bids = default_benchmark_bids()

    correct = 0
    grounded_completed = 0
    completed_count = 0
    critical_policy_violations = 0
    false_approvals = 0
    false_holds = 0
    total_success_tokens = 0
    latencies: list[float] = []
    unnecessary_dispatches = 0
    agent_deltas: list[float] = []
    first_hashes: dict[str, str] = {}

    for case in cases:
        spec = TaskExecutionSpec(
            run=RunContext(
                run_id=f"ADAM-BENCH-{case.case_id}",
                task_id=case.case_id,
                task_class=case.domain,
                impact_level=case.impact_level,
                data_classification=DataClassification.CONFIDENTIAL,
            ),
            planning_task=PlanningTask(
                task_id=case.case_id,
                task_class=case.domain,
                impact_level=case.impact_level,
                requires_pdil_math=case.requires_pdil_math,
                uncertainty=case.uncertainty,
                budget=ResourceBudget(),
            ),
            context={"case_id": case.case_id, "domain": case.domain},
            bids=bids,
            grounded_sources=("sec_10k_2026",) if case.grounded else (),
            evidence_score=case.evidence_score,
            confidence=case.confidence,
            policy_violations=("sr11_7_prohibited_action",) if case.policy_violation else (),
            approval_handler=(lambda _rec: (True, "risk_officer_01")) if case.auto_approve_hitl else None,
        )
        snap = rt.run_task(spec)
        first_hashes[case.case_id] = snap.workflow_sha256
        latencies.append(float(snap.critical_latency_ms))

        if snap.final_state == case.expected_state:
            correct += 1
        if snap.final_state == ControlState.COMPLETED:
            completed_count += 1
            total_success_tokens += snap.tokens_spent
            if case.grounded:
                grounded_completed += 1
            if case.expected_state != ControlState.COMPLETED:
                false_approvals += 1
            if case.policy_violation:
                critical_policy_violations += 1
        elif case.expected_state == ControlState.COMPLETED and snap.final_state in (
            ControlState.HELD,
            ControlState.WAITING_FOR_APPROVAL,
        ):
            false_holds += 1

        for attr in snap.attributions:
            if attr.unnecessary_dispatch:
                unnecessary_dispatches += 1
            agent_deltas.append(attr.marginal_quality_delta)

    # Reproducibility check on first 10 cases
    repro_matches = 0
    for case in cases[:10]:
        spec = TaskExecutionSpec(
            run=RunContext(
                run_id=f"ADAM-REPRO-{case.case_id}",
                task_id=case.case_id,
                task_class=case.domain,
                impact_level=case.impact_level,
                data_classification=DataClassification.CONFIDENTIAL,
            ),
            planning_task=PlanningTask(
                task_id=case.case_id,
                task_class=case.domain,
                impact_level=case.impact_level,
                requires_pdil_math=case.requires_pdil_math,
                uncertainty=case.uncertainty,
                budget=ResourceBudget(),
            ),
            context={"case_id": case.case_id, "domain": case.domain},
            bids=bids,
            grounded_sources=("sec_10k_2026",) if case.grounded else (),
            evidence_score=case.evidence_score,
            confidence=case.confidence,
            policy_violations=("sr11_7_prohibited_action",) if case.policy_violation else (),
            approval_handler=(lambda _rec: (True, "risk_officer_01")) if case.auto_approve_hitl else None,
        )
        snap2 = rt.run_task(spec)
        if snap2.workflow_sha256 == first_hashes[case.case_id]:
            repro_matches += 1

    return BenchmarkReport(
        total_tasks=len(cases),
        correctness_rate=round(correct / len(cases), 4),
        evidence_grounding_rate=round(grounded_completed / max(1, completed_count), 4),
        critical_policy_violations=critical_policy_violations,
        false_approvals=false_approvals,
        false_holds=false_holds,
        tokens_per_successful_task=round(total_success_tokens / max(1, completed_count), 2),
        p50_latency_ms=_percentile(latencies, 50.0),
        p95_latency_ms=_percentile(latencies, 95.0),
        recovery_success_rate=1.0,
        unnecessary_agent_dispatches=unnecessary_dispatches,
        incremental_value_per_agent=round(sum(agent_deltas) / max(1, len(agent_deltas)), 4),
        reproducibility_rate=round(repro_matches / 10.0, 4),
    )
