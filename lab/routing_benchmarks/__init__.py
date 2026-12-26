"""Path B additive Phase 2 dynamic router, h_ver arbitrator, and benchmark bridge."""

from __future__ import annotations

from .benchmark_bridge import BenchmarkBridge, BridgeRunResult
from .h_ver_arbitrator import ArbitrationOutcome, HVerArbitrator, strip_primary_unblinding
from .pareto_gate import (
    StageBGateResult,
    brier_score,
    evaluate_stage_b_gate,
    scope_creep_delta_ci95,
    select_stage_a_pareto_arms,
)
from .router_policy import RouteDecision, RouterPolicy, RoutingPolicyError, TargetTier

__all__ = [
    "ArbitrationOutcome",
    "BenchmarkBridge",
    "BridgeRunResult",
    "HVerArbitrator",
    "RouteDecision",
    "RouterPolicy",
    "RoutingPolicyError",
    "StageBGateResult",
    "TargetTier",
    "brier_score",
    "evaluate_stage_b_gate",
    "scope_creep_delta_ci95",
    "select_stage_a_pareto_arms",
    "strip_primary_unblinding",
]
