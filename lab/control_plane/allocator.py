"""Sprint 2: Resource Allocator — Contract Net bidding, reliability scoring, and correlated-failure modeling.

Subordinate to ControlKernel. Integrates with Path A ``LlmRouterPort`` and ``MessageBusPort``.
Pheromone signals update only after measured outcomes and never override policy/eligibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from lab.control_plane.contracts import (
    ControlPolicy,
    DataClassification,
    ResourceBudget,
    load_control_policy,
)
from src.adam.core.ports import LlmRouterPort, MessageBusPort

_CLASSIFICATION_RANK: dict[DataClassification, int] = {
    DataClassification.PUBLIC: 0,
    DataClassification.INTERNAL: 1,
    DataClassification.CONFIDENTIAL: 2,
    DataClassification.RESTRICTED: 3,
}


class ReliabilityProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    historical_brier_score: float = Field(0.20, ge=0.0, le=1.0)
    benchmark_pass_rate: float = Field(0.90, ge=0.0, le=1.0)


class BidConstraints(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    data_classification: DataClassification = DataClassification.CONFIDENTIAL
    approved_execution_profile: str = "local"
    requires_external_egress: bool = False


class AvailabilityProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    concurrency_slots: int = Field(1, ge=0)
    timeout_ms: int = Field(10000, ge=1)


class AgentBid(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_id: str = Field(..., min_length=1)
    model_alias: str = Field(..., min_length=1)
    model_family: str = Field(..., min_length=1)
    prompt_sha256: str = Field("default_prompt", min_length=1)
    data_source_id: str = Field("default_source", min_length=1)
    estimated_tokens: int = Field(..., ge=1)
    estimated_latency_ms: int = Field(..., ge=1)
    capabilities: tuple[str, ...] = ()
    reliability: ReliabilityProfile = Field(default_factory=ReliabilityProfile)
    constraints: BidConstraints = Field(default_factory=BidConstraints)
    availability: AvailabilityProfile = Field(default_factory=AvailabilityProfile)


class AllocationRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    task_class: str = "general_analytical"
    required_capabilities: tuple[str, ...] = ()
    data_classification: DataClassification = DataClassification.INTERNAL
    allow_external_egress: bool = False
    allowed_profiles: tuple[str, ...] = ("local", "offline", "core")
    team_size: int = Field(1, ge=1, le=8)
    budget: ResourceBudget = Field(default_factory=ResourceBudget)


@dataclass(frozen=True)
class ScoredBid:
    bid: AgentBid
    base_score: float
    correlation_penalty: float
    final_score: float
    router_metadata: dict


@dataclass(frozen=True)
class AllocationDecision:
    selected: tuple[ScoredBid, ...]
    rejected: dict[str, tuple[str, ...]]
    total_estimated_tokens: int
    max_estimated_latency_ms: int
    independence_score: float


def _correlation_axes(a: AgentBid, b: AgentBid) -> int:
    axes = 0
    if a.model_family == b.model_family or a.model_alias == b.model_alias:
        axes += 1
    if a.prompt_sha256 == b.prompt_sha256:
        axes += 1
    if a.data_source_id == b.data_source_id:
        axes += 1
    return axes


class ResourceAllocator:
    """Deterministic CNP allocator with eligibility gates, Brier reliability, and correlated-failure penalties."""

    def __init__(
        self,
        policy: Optional[ControlPolicy] = None,
        llm_router: Optional[LlmRouterPort] = None,
        message_bus: Optional[MessageBusPort] = None,
    ) -> None:
        self.policy = policy or load_control_policy()
        self.llm_router = llm_router
        self.message_bus = message_bus
        self._pheromones: dict[tuple[str, str], float] = {}

    def pheromone_signal(self, agent_id: str, task_class: str) -> float:
        return self._pheromones.get((agent_id, task_class), 0.0)

    def record_outcome(
        self,
        *,
        agent_id: str,
        task_class: str,
        measured_quality: float,
        passed_layer0: bool,
    ) -> float:
        """Update pheromone ONLY after measured evaluation; Layer 0 failure sharply decays signal."""
        key = (agent_id, task_class)
        prev = self._pheromones.get(key, 0.0)
        decay = self.policy.allocator.pheromone_decay
        delta = (measured_quality - 0.5) if passed_layer0 else -0.5
        updated = max(-1.0, min(1.0, prev * decay + (1.0 - decay) * delta))
        self._pheromones[key] = updated
        if self.message_bus is not None:
            self.message_bus.publish(
                "control.allocator.pheromone",
                {
                    "agent_id": agent_id,
                    "task_class": task_class,
                    "measured_quality": measured_quality,
                    "passed_layer0": passed_layer0,
                    "pheromone": updated,
                },
            )
        return updated

    def _eligibility_reasons(self, bid: AgentBid, req: AllocationRequest) -> tuple[str, ...]:
        reasons: list[str] = []
        missing_caps = sorted(set(req.required_capabilities) - set(bid.capabilities))
        if missing_caps:
            reasons.append(f"missing_capabilities:{','.join(missing_caps)}")
        if _CLASSIFICATION_RANK[bid.constraints.data_classification] < _CLASSIFICATION_RANK[req.data_classification]:
            reasons.append("insufficient_data_classification")
        if bid.constraints.requires_external_egress and not req.allow_external_egress:
            reasons.append("external_egress_forbidden")
        if bid.constraints.approved_execution_profile not in req.allowed_profiles:
            reasons.append(f"unapproved_profile:{bid.constraints.approved_execution_profile}")
        if bid.availability.concurrency_slots < 1:
            reasons.append("no_concurrency_slots")
        if bid.estimated_tokens > req.budget.token_budget:
            reasons.append("exceeds_token_budget")
        if bid.estimated_latency_ms > req.budget.latency_deadline_ms:
            reasons.append("exceeds_latency_deadline")
        if bid.reliability.benchmark_pass_rate < self.policy.allocator.min_benchmark_pass_rate:
            reasons.append("below_min_benchmark_pass_rate")
        return tuple(reasons)

    def _base_score(self, bid: AgentBid, req: AllocationRequest) -> float:
        reliability = 0.55 * (1.0 - bid.reliability.historical_brier_score) + 0.45 * bid.reliability.benchmark_pass_rate
        token_eff = 1.0 - min(1.0, bid.estimated_tokens / req.budget.token_budget)
        latency_eff = 1.0 - min(1.0, bid.estimated_latency_ms / req.budget.latency_deadline_ms)
        efficiency = 0.6 * token_eff + 0.4 * latency_eff
        pheromone = self.pheromone_signal(bid.agent_id, req.task_class) * self.policy.allocator.pheromone_weight
        return round(0.75 * reliability + 0.25 * efficiency + pheromone, 6)

    def allocate(self, req: AllocationRequest, bids: Sequence[AgentBid]) -> AllocationDecision:
        eligible: list[AgentBid] = []
        rejected: dict[str, tuple[str, ...]] = {}
        for bid in bids:
            reasons = self._eligibility_reasons(bid, req)
            if reasons:
                rejected[bid.agent_id] = reasons
            else:
                eligible.append(bid)

        selected: list[ScoredBid] = []
        remaining_tokens = req.budget.token_budget
        pool = list(eligible)
        penalty_unit = self.policy.allocator.correlated_failure_penalty

        while pool and len(selected) < req.team_size:
            candidates: list[ScoredBid] = []
            for bid in pool:
                if bid.estimated_tokens > remaining_tokens:
                    continue
                base = self._base_score(bid, req)
                corr = 0.0
                if selected:
                    shared_ratios = [_correlation_axes(bid, s.bid) / 3.0 for s in selected]
                    corr = round(penalty_unit * max(shared_ratios), 6)
                router_meta = dict(self.llm_router.route(req.task_class)) if self.llm_router else {}
                candidates.append(
                    ScoredBid(
                        bid=bid,
                        base_score=base,
                        correlation_penalty=corr,
                        final_score=round(base - corr, 6),
                        router_metadata=router_meta,
                    )
                )
            if not candidates:
                break
            candidates.sort(key=lambda s: (-s.final_score, s.bid.estimated_tokens, s.bid.agent_id))
            winner = candidates[0]
            selected.append(winner)
            remaining_tokens -= winner.bid.estimated_tokens
            pool.remove(winner.bid)

        for leftover in pool:
            if leftover.estimated_tokens > remaining_tokens:
                rejected[leftover.agent_id] = ("insufficient_remaining_token_budget",)

        if len(selected) <= 1:
            independence = 1.0 if selected else 0.0
        else:
            pair_scores = [
                1.0 - (_correlation_axes(selected[i].bid, selected[j].bid) / 3.0)
                for i in range(len(selected))
                for j in range(i + 1, len(selected))
            ]
            independence = round(sum(pair_scores) / len(pair_scores), 4)

        return AllocationDecision(
            selected=tuple(selected),
            rejected=rejected,
            total_estimated_tokens=sum(s.bid.estimated_tokens for s in selected),
            max_estimated_latency_ms=max((s.bid.estimated_latency_ms for s in selected), default=0),
            independence_score=independence,
        )
