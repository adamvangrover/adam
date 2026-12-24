"""Module A (Macro): Contract Net Protocol (CNP) Token-Budgeted Auction Router & Pheromone Decay."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field

from core.engine.swarm.pheromone_board import Pheromone, PheromoneBoard
from src.adam.core.ports import HaltLatchPort
from src.adam.lab.orchestration._governance import (
    GateVerdict,
    ProvOTraceEmitter,
    ProvOTraceRecord,
    canonical_sha256,
    check_halt_latch,
)

DEFAULT_MODEL_REGISTRY_PATH = Path("config/model_registry_v3.yaml")


class TaskBid(BaseModel):
    """Agent bid submitted in response to a CNP task solicitation."""

    model_config = ConfigDict(strict=True, extra="forbid")

    agent_id: str = Field(..., min_length=1)
    model_alias: str = Field(..., min_length=1)
    est_tokens: int = Field(..., gt=0)
    est_latency_ms: float = Field(..., gt=0.0)
    historical_brier_score: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)


class ModelSpec(BaseModel):
    """Model registry entry loaded from ``config/model_registry_v3.yaml``."""

    model_config = ConfigDict(strict=True, extra="forbid")

    api_model_id: str
    tier_id: str
    family: str
    mnpi_vpc_eligible: bool
    cost_per_1m_input_usd: float = Field(..., ge=0.0)
    cost_per_1m_output_usd: float = Field(..., ge=0.0)
    max_wall_clock_sec: int = Field(default=300, gt=0)
    best_fit_workflows: list[str] = Field(default_factory=list)


class TaskSpec(BaseModel):
    """Task specification broadcast during a CNP auction round."""

    model_config = ConfigDict(strict=True, extra="forbid")

    task_id: str = Field(..., min_length=1)
    workflow_id: str = Field(default="ADAM-01")
    description: str = Field(default="")
    requires_mnpi_vpc: bool = False
    est_input_tokens: int = Field(default=1000, gt=0)
    est_output_tokens: int = Field(default=500, gt=0)
    parent_run_id: str | None = None


class AuctionAward(BaseModel):
    """Outcome of a single Contract Net Protocol auction round."""

    model_config = ConfigDict(strict=True, extra="forbid")

    task_id: str
    winning_bid: TaskBid | None = None
    utility_score: float | None = None
    est_cost_usd: float | None = None
    rejected_bids: dict[str, str] = Field(default_factory=dict)
    verdict: GateVerdict
    trace_record: ProvOTraceRecord


BidderFn = Callable[[TaskSpec, ModelSpec], Awaitable[TaskBid | None] | TaskBid | None]


class DecayingPheromoneBoard(PheromoneBoard):
    """Path B extension of ``PheromoneBoard`` adding exponential half-life evaporation."""

    def __init__(self) -> None:
        super().__init__()  # type: ignore[no-untyped-call]

    async def evaporate(
        self,
        half_life_seconds: float,
        *,
        now: float | None = None,
        min_intensity: float = 0.01,
    ) -> int:
        """Apply exponential decay ``I(t) = I0 * 0.5 ** (dt / half_life)`` and prune stale signals."""
        if half_life_seconds <= 0.0:
            raise ValueError("half_life_seconds must be positive")
        current_time = time.time() if now is None else now
        pruned = 0

        async with self._lock:
            for signal_type in list(self._pheromones.keys()):
                surviving: list[Pheromone] = []
                for pheromone in self._pheromones[signal_type]:
                    age_seconds = max(0.0, current_time - pheromone.timestamp)
                    decayed = pheromone.intensity * (0.5 ** (age_seconds / half_life_seconds))
                    if decayed >= min_intensity:
                        pheromone.intensity = decayed
                        pheromone.timestamp = current_time
                        surviving.append(pheromone)
                    else:
                        pruned += 1
                if surviving:
                    self._pheromones[signal_type] = surviving
                else:
                    del self._pheromones[signal_type]

        return pruned


def load_model_registry(registry_path: str | os.PathLike[str] = DEFAULT_MODEL_REGISTRY_PATH) -> tuple[dict[str, ModelSpec], set[str]]:
    """Load model specs and blocked model IDs from a YAML model registry."""
    raw: dict[str, Any] = yaml.safe_load(Path(registry_path).read_text(encoding="utf-8")) or {}
    blocked = {str(m) for m in (raw.get("blocked_models") or [])}
    models: dict[str, ModelSpec] = {}

    tiers = raw.get("tiers")
    if isinstance(tiers, dict):
        for tier_id, tier_doc in tiers.items():
            if not isinstance(tier_doc, dict):
                continue
            for entry in tier_doc.get("models") or []:
                spec = ModelSpec(
                    api_model_id=str(entry["api_model_id"]),
                    tier_id=str(tier_doc.get("tier_id", tier_id)),
                    family=str(entry.get("family", "unknown")),
                    mnpi_vpc_eligible=bool(entry.get("mnpi_vpc_eligible", False)),
                    cost_per_1m_input_usd=float(entry.get("cost_per_1m_input_usd", 0.0)),
                    cost_per_1m_output_usd=float(entry.get("cost_per_1m_output_usd", 0.0)),
                    max_wall_clock_sec=int(entry.get("max_wall_clock_sec", 300)),
                    best_fit_workflows=[str(w) for w in (entry.get("best_fit_workflows") or [])],
                )
                models[spec.api_model_id] = spec
    elif isinstance(raw.get("models"), list):
        for entry in raw["models"]:
            spec = ModelSpec(
                api_model_id=str(entry["api_model_id"]),
                tier_id=str(entry.get("tier_id", "T2")),
                family=str(entry.get("family", "unknown")),
                mnpi_vpc_eligible=bool(entry.get("mnpi_vpc_eligible", False)),
                cost_per_1m_input_usd=float(entry.get("cost_per_1m_input_usd", 0.0)),
                cost_per_1m_output_usd=float(entry.get("cost_per_1m_output_usd", 0.0)),
                max_wall_clock_sec=int(entry.get("max_wall_clock_sec", 300)),
                best_fit_workflows=[str(w) for w in (entry.get("best_fit_workflows") or [])],
            )
            models[spec.api_model_id] = spec

    return models, blocked


def estimate_bid_cost_usd(bid: TaskBid, model: ModelSpec, task_spec: TaskSpec) -> float:
    """Estimate USD cost for a bid proportional to the task's input/output token split."""
    total_spec_tokens = task_spec.est_input_tokens + task_spec.est_output_tokens
    input_ratio = task_spec.est_input_tokens / total_spec_tokens
    in_tokens = bid.est_tokens * input_ratio
    out_tokens = bid.est_tokens * (1.0 - input_ratio)
    cost = (in_tokens * model.cost_per_1m_input_usd + out_tokens * model.cost_per_1m_output_usd) / 1_000_000.0
    return round(cost, 8)


def compute_bid_utility(
    bid: TaskBid,
    model: ModelSpec,
    task_spec: TaskSpec,
    budget_ceiling: int,
    *,
    w_calibration: float = 0.50,
    w_cost: float = 0.30,
    w_latency: float = 0.20,
) -> float:
    """Deterministic utility in ``[0.0, 1.0]`` balancing calibration, token/USD cost, and latency."""
    calibration = (1.0 - bid.historical_brier_score) * bid.confidence
    token_efficiency = max(0.0, 1.0 - (bid.est_tokens / float(budget_ceiling)))
    est_usd = estimate_bid_cost_usd(bid, model, task_spec)
    cost_score = 0.5 * token_efficiency + 0.5 * (1.0 / (1.0 + est_usd * 10.0))
    max_latency_ms = float(model.max_wall_clock_sec * 1000)
    latency_score = max(0.0, 1.0 - min(bid.est_latency_ms, max_latency_ms) / max_latency_ms)
    utility = w_calibration * calibration + w_cost * cost_score + w_latency * latency_score
    return round(utility, 6)


class ContractNetRouter:
    """Token-budgeted Contract Net Protocol (CNP) router with halt-latch and PROV-O tracing."""

    def __init__(
        self,
        registry_path: str | os.PathLike[str] = DEFAULT_MODEL_REGISTRY_PATH,
        *,
        pheromone_board: DecayingPheromoneBoard | None = None,
        halt_latch: HaltLatchPort | None = None,
        halt_file: str | os.PathLike[str] = ".adam_halt",
        trace_emitter: ProvOTraceEmitter | None = None,
    ) -> None:
        self.models, self.blocked_models = load_model_registry(registry_path)
        self.pheromone_board = pheromone_board or DecayingPheromoneBoard()
        self.halt_latch = halt_latch
        self.halt_file = halt_file
        self.trace_emitter = trace_emitter or ProvOTraceEmitter()
        self._bidders: dict[str, tuple[str, BidderFn]] = {}

    def register_bidder(self, agent_id: str, model_alias: str, bidder_fn: BidderFn) -> None:
        """Register an agent bidder bound to a model alias in the registry."""
        self._bidders[agent_id] = (model_alias, bidder_fn)

    async def _collect_bids(self, task_spec: TaskSpec) -> list[TaskBid]:
        collected: list[TaskBid] = []
        for agent_id, (model_alias, bidder_fn) in sorted(self._bidders.items()):
            check_halt_latch(self.halt_latch, self.halt_file)
            spec = self.models.get(model_alias)
            if spec is None:
                continue
            maybe_bid = bidder_fn(task_spec, spec)
            bid = await maybe_bid if asyncio.iscoroutine(maybe_bid) or isinstance(maybe_bid, Awaitable) else maybe_bid
            if bid is not None:
                if bid.agent_id != agent_id:
                    bid = bid.model_copy(update={"agent_id": agent_id})
                collected.append(bid)
        return collected

    async def solicit_and_award(
        self,
        task_spec: TaskSpec,
        budget_ceiling: int,
        min_confidence: float = 0.5,
        *,
        bids: Sequence[TaskBid] | None = None,
        max_cost_usd: float | None = None,
    ) -> AuctionAward:
        """Broadcast task spec, filter non-compliant bids, and award the top-utility contract."""
        check_halt_latch(self.halt_latch, self.halt_file)
        if budget_ceiling <= 0:
            raise ValueError("budget_ceiling must be positive")

        candidate_bids = list(bids) if bids is not None else await self._collect_bids(task_spec)
        rejected: dict[str, str] = {}
        eligible: list[tuple[float, float, TaskBid]] = []

        for bid in candidate_bids:
            check_halt_latch(self.halt_latch, self.halt_file)
            key = f"{bid.agent_id}:{bid.model_alias}"
            if bid.model_alias in self.blocked_models:
                rejected[key] = "BLOCKED_MODEL"
                continue
            model = self.models.get(bid.model_alias)
            if model is None:
                rejected[key] = "UNREGISTERED_MODEL"
                continue
            if task_spec.requires_mnpi_vpc and not model.mnpi_vpc_eligible:
                rejected[key] = "MNPI_VPC_INELIGIBLE"
                continue
            if bid.est_tokens > budget_ceiling:
                rejected[key] = f"OVER_TOKEN_BUDGET:{bid.est_tokens}>{budget_ceiling}"
                continue
            est_usd = estimate_bid_cost_usd(bid, model, task_spec)
            if max_cost_usd is not None and est_usd > max_cost_usd:
                rejected[key] = f"OVER_USD_BUDGET:{est_usd}>{max_cost_usd}"
                continue
            if bid.confidence < min_confidence:
                rejected[key] = f"BELOW_MIN_CONFIDENCE:{bid.confidence}<{min_confidence}"
                continue

            utility = compute_bid_utility(bid, model, task_spec, budget_ceiling)
            eligible.append((utility, est_usd, bid))

        if not eligible:
            trace = self.trace_emitter.emit(
                activity="cnp_auction",
                variant_sha256=canonical_sha256({"task_id": task_spec.task_id, "winner": None}),
                token_cost=0,
                gate_verdict="REJECT",
                parent_run_id=task_spec.parent_run_id,
                metadata={"task_id": task_spec.task_id, "rejected_bids": rejected},
            )
            return AuctionAward(
                task_id=task_spec.task_id,
                winning_bid=None,
                utility_score=None,
                est_cost_usd=None,
                rejected_bids=rejected,
                verdict="REJECT",
                trace_record=trace,
            )

        eligible.sort(key=lambda item: (-item[0], item[2].est_tokens, item[2].agent_id, item[2].model_alias))
        best_utility, best_cost, winner = eligible[0]

        await self.pheromone_board.deposit(
            signal_type=f"cnp_award:{task_spec.workflow_id}",
            data={"task_id": task_spec.task_id, "agent_id": winner.agent_id, "model_alias": winner.model_alias},
            intensity=best_utility,
            source=winner.agent_id,
        )

        trace = self.trace_emitter.emit(
            activity="cnp_auction",
            variant_sha256=canonical_sha256(winner),
            token_cost=winner.est_tokens,
            gate_verdict="HOLD",
            parent_run_id=task_spec.parent_run_id,
            metadata={
                "task_id": task_spec.task_id,
                "winner_agent": winner.agent_id,
                "winner_model": winner.model_alias,
                "utility_score": best_utility,
                "est_cost_usd": best_cost,
                "rejected_count": len(rejected),
            },
        )
        return AuctionAward(
            task_id=task_spec.task_id,
            winning_bid=winner,
            utility_score=best_utility,
            est_cost_usd=best_cost,
            rejected_bids=rejected,
            verdict="HOLD",
            trace_record=trace,
        )
