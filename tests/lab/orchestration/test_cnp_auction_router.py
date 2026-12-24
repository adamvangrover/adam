"""Unit tests for Module A: CNP token-budgeted auction routing and pheromone decay."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.adam.lab.orchestration import (
    ContractNetRouter,
    DecayingPheromoneBoard,
    HaltLatchTriggeredError,
    ProvOTraceEmitter,
    TaskBid,
    TaskSpec,
)


@pytest.mark.asyncio
async def test_cnp_rejects_over_budget_and_non_vpc_eligible_bids(tmp_path: Path) -> None:
    trace_file = tmp_path / "cnp_prov.jsonl"
    emitter = ProvOTraceEmitter(trace_path=trace_file)
    router = ContractNetRouter(
        registry_path="config/model_registry_v3.yaml",
        halt_file=tmp_path / ".adam_halt",
        trace_emitter=emitter,
    )
    task = TaskSpec(
        task_id="deal-mnpi-001",
        workflow_id="ADAM-01",
        description="Underwrite private credit MNPI packet",
        requires_mnpi_vpc=True,
        parent_run_id="root-run-1",
    )

    bids = [
        TaskBid(
            agent_id="frontier_agent",
            model_alias="claude-opus-4-7",
            est_tokens=2000,
            est_latency_ms=4000.0,
            historical_brier_score=0.08,
            confidence=0.95,
        ),
        TaskBid(
            agent_id="blocked_agent",
            model_alias="gpt-6.1-astra",
            est_tokens=1500,
            est_latency_ms=2000.0,
            historical_brier_score=0.10,
            confidence=0.92,
        ),
        TaskBid(
            agent_id="overbudget_vpc_agent",
            model_alias="gpt-oss-120b-vpc",
            est_tokens=9000,
            est_latency_ms=3000.0,
            historical_brier_score=0.12,
            confidence=0.90,
        ),
        TaskBid(
            agent_id="lowconf_vpc_agent",
            model_alias="qwen-3-72b-vpc",
            est_tokens=2500,
            est_latency_ms=2500.0,
            historical_brier_score=0.15,
            confidence=0.40,
        ),
        TaskBid(
            agent_id="sovereign_winner",
            model_alias="deepseek-r2-vpc",
            est_tokens=3000,
            est_latency_ms=3500.0,
            historical_brier_score=0.11,
            confidence=0.88,
        ),
    ]

    award = await router.solicit_and_award(task, budget_ceiling=5000, min_confidence=0.70, bids=bids)

    assert award.winning_bid is not None
    assert award.winning_bid.agent_id == "sovereign_winner"
    assert award.winning_bid.model_alias == "deepseek-r2-vpc"
    assert award.rejected_bids["frontier_agent:claude-opus-4-7"] == "MNPI_VPC_INELIGIBLE"
    assert award.rejected_bids["blocked_agent:gpt-6.1-astra"] == "BLOCKED_MODEL"
    assert award.rejected_bids["overbudget_vpc_agent:gpt-oss-120b-vpc"].startswith("OVER_TOKEN_BUDGET")
    assert award.rejected_bids["lowconf_vpc_agent:qwen-3-72b-vpc"].startswith("BELOW_MIN_CONFIDENCE")
    assert len(emitter.records) == 1
    assert emitter.records[0].parent_run_id == "root-run-1"


@pytest.mark.asyncio
async def test_cnp_broadcasts_to_registered_bidders_and_aborts_on_halt(tmp_path: Path) -> None:
    halt_file = tmp_path / ".adam_halt"
    router = ContractNetRouter(registry_path="config/model_registry_v3.yaml", halt_file=halt_file)

    router.register_bidder(
        "agent_fast",
        "gemini-4-flash",
        lambda spec, model: TaskBid(
            agent_id="agent_fast",
            model_alias=model.api_model_id,
            est_tokens=1200,
            est_latency_ms=900.0,
            historical_brier_score=0.10,
            confidence=0.90,
        ),
    )
    router.register_bidder(
        "agent_slow",
        "gpt-6.3-astra",
        lambda spec, model: TaskBid(
            agent_id="agent_slow",
            model_alias=model.api_model_id,
            est_tokens=4500,
            est_latency_ms=15000.0,
            historical_brier_score=0.12,
            confidence=0.88,
        ),
    )

    task = TaskSpec(task_id="public-001", workflow_id="ADAM-04", requires_mnpi_vpc=False)
    award = await router.solicit_and_award(task, budget_ceiling=5000, min_confidence=0.7)
    assert award.winning_bid is not None
    assert award.winning_bid.agent_id == "agent_fast"

    halt_file.write_text("halt auction", encoding="utf-8")
    with pytest.raises(HaltLatchTriggeredError):
        await router.solicit_and_award(task, budget_ceiling=5000, min_confidence=0.7)


@pytest.mark.asyncio
async def test_pheromone_board_exponential_evaporation_prunes_stale_signals() -> None:
    board = DecayingPheromoneBoard()
    await board.deposit("risk_alert", {"issuer": "ACME"}, intensity=1.0, source="sentinel")
    await board.deposit("weak_signal", {"issuer": "BETA"}, intensity=0.05, source="swarm")

    # Pin timestamps deterministically
    t0 = 1_700_000_000.0
    for signals in board._pheromones.values():
        for p in signals:
            p.timestamp = t0

    # After 1 half-life (60s): 1.0 -> 0.5, 0.05 -> 0.025 (both survive min_intensity=0.02)
    pruned_1 = await board.evaporate(half_life_seconds=60.0, now=t0 + 60.0, min_intensity=0.02)
    assert pruned_1 == 0
    assert math.isclose(board._pheromones["risk_alert"][0].intensity, 0.5, rel_tol=1e-6)

    # After 2 more half-lives (120s): 0.5 -> 0.125 (survives), 0.025 -> 0.00625 (pruned)
    pruned_2 = await board.evaporate(half_life_seconds=60.0, now=t0 + 180.0, min_intensity=0.02)
    assert pruned_2 == 1
    assert "weak_signal" not in board._pheromones
    assert math.isclose(board._pheromones["risk_alert"][0].intensity, 0.125, rel_tol=1e-6)
