"""Sprint 2 unit tests: Resource Allocator eligibility, correlated-failure penalty, and pheromones."""

from lab.control_plane.allocator import (
    AgentBid,
    AllocationRequest,
    AvailabilityProfile,
    BidConstraints,
    ReliabilityProfile,
    ResourceAllocator,
)
from lab.control_plane.contracts import DataClassification, ResourceBudget
from src.adam.core.adapters.local import InMemoryMessageBus, StaticLlmRouter


def _bid(
    agent_id: str,
    *,
    model_alias: str = "model_a",
    model_family: str = "family_a",
    prompt_sha: str = "p1",
    data_source: str = "src1",
    tokens: int = 8000,
    latency: int = 3000,
    brier: float = 0.12,
    pass_rate: float = 0.95,
    egress: bool = False,
    classification: DataClassification = DataClassification.CONFIDENTIAL,
    caps: tuple[str, ...] = ("credit_analysis", "reconciliation"),
) -> AgentBid:
    return AgentBid(
        agent_id=agent_id,
        model_alias=model_alias,
        model_family=model_family,
        prompt_sha256=prompt_sha,
        data_source_id=data_source,
        estimated_tokens=tokens,
        estimated_latency_ms=latency,
        capabilities=caps,
        reliability=ReliabilityProfile(historical_brier_score=brier, benchmark_pass_rate=pass_rate),
        constraints=BidConstraints(data_classification=classification, requires_external_egress=egress),
        availability=AvailabilityProfile(concurrency_slots=2, timeout_ms=10000),
    )


def test_allocator_enforces_hard_eligibility_gates():
    alloc = ResourceAllocator(llm_router=StaticLlmRouter())
    req = AllocationRequest(
        task_id="T1",
        task_class="credit_underwriting",
        required_capabilities=("credit_analysis",),
        data_classification=DataClassification.CONFIDENTIAL,
        allow_external_egress=False,
        budget=ResourceBudget(token_budget=15000, latency_deadline_ms=10000),
    )
    bids = [
        _bid("egress_agent", egress=True),
        _bid("public_only", classification=DataClassification.PUBLIC),
        _bid("over_budget", tokens=20000),
        _bid("low_pass", pass_rate=0.50),
        _bid("valid_agent", tokens=9000),
    ]
    decision = alloc.allocate(req, bids)
    assert [s.bid.agent_id for s in decision.selected] == ["valid_agent"]
    assert "external_egress_forbidden" in decision.rejected["egress_agent"]
    assert "insufficient_data_classification" in decision.rejected["public_only"]
    assert "exceeds_token_budget" in decision.rejected["over_budget"]
    assert "below_min_benchmark_pass_rate" in decision.rejected["low_pass"]


def test_correlated_failure_penalty_prefers_independent_second_evaluator():
    alloc = ResourceAllocator()
    req = AllocationRequest(
        task_id="T2",
        required_capabilities=("credit_analysis",),
        team_size=2,
        budget=ResourceBudget(token_budget=30000),
    )
    primary = _bid("primary_a", model_alias="m1", model_family="fam_x", prompt_sha="p1", data_source="s1", brier=0.10)
    clone = _bid("clone_a", model_alias="m1", model_family="fam_x", prompt_sha="p1", data_source="s1", brier=0.11)
    independent = _bid(
        "indep_b", model_alias="m2", model_family="fam_y", prompt_sha="p2", data_source="s2", brier=0.14
    )
    decision = alloc.allocate(req, [primary, clone, independent])
    chosen_ids = [s.bid.agent_id for s in decision.selected]
    assert chosen_ids == ["primary_a", "indep_b"]
    assert decision.independence_score == 1.0


def test_pheromone_updates_post_measurement_and_never_overrides_policy():
    bus = InMemoryMessageBus()
    alloc = ResourceAllocator(message_bus=bus)
    sig = alloc.record_outcome(agent_id="egress_agent", task_class="credit", measured_quality=0.99, passed_layer0=True)
    assert sig > 0.0
    assert len(bus.published) == 1
    assert bus.published[0][0] == "control.allocator.pheromone"

    req = AllocationRequest(
        task_id="T3",
        task_class="credit",
        required_capabilities=("credit_analysis",),
        allow_external_egress=False,
    )
    decision = alloc.allocate(req, [_bid("egress_agent", egress=True)])
    assert decision.selected == ()
    assert "external_egress_forbidden" in decision.rejected["egress_agent"]
