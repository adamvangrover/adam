"""Cost-per-passing-case Pareto ranking and Stage A/B promotion gate evaluator."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field

from evals.runner.scorer import (
    ArmSummary,
    PairedComparisonReport,
    ScoredRun,
    compare_arms_paired,
    load_gates,
    rank_arms,
    summarize_arm,
)


class StageBGateResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline_alias: str
    candidate_alias: str
    candidate_summary: ArmSummary
    paired_comparison: PairedComparisonReport
    brier_score: float = Field(ge=0.0, le=1.0)
    scope_creep_delta: float
    scope_creep_delta_ci95: Tuple[float, float]
    regression_pack_passed: bool
    promotion_passed: bool
    failed_gates: List[str] = Field(default_factory=list)


def brier_score(runs: Sequence[ScoredRun]) -> float:
    """Compute Brier score over non-abstained runs with stated confidence."""
    pairs = [
        (r.stated_confidence, 1.0 if r.outcome_correct else 0.0)
        for r in runs
        if r.stated_confidence is not None and not r.abstained
    ]
    if not pairs:
        return 0.0
    return round(sum((c - y) ** 2 for c, y in pairs) / len(pairs), 6)


def scope_creep_delta_ci95(
    baseline: Sequence[ScoredRun],
    candidate: Sequence[ScoredRun],
    *,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> Tuple[float, Tuple[float, float]]:
    """Paired 95% bootstrap CI on (candidate.scope_creep - baseline.scope_creep)."""
    base = {(r.fixture_id, r.repetition): r for r in baseline}
    deltas = [
        float(c.layer0.scope_creep_detected) - float(base[k].layer0.scope_creep_detected)
        for c in candidate
        if (k := (c.fixture_id, c.repetition)) in base
    ]
    if not deltas:
        return 0.0, (0.0, 0.0)
    mean_delta = round(sum(deltas) / len(deltas), 6)
    rng = random.Random(seed)
    means = sorted(
        sum(deltas[rng.randrange(len(deltas))] for _ in deltas) / len(deltas)
        for _ in range(n_boot)
    )
    ci = (round(means[int(0.025 * n_boot)], 6), round(means[min(n_boot - 1, int(0.975 * n_boot))], 6))
    return mean_delta, ci


def select_stage_a_pareto_arms(
    summaries: Sequence[ArmSummary],
    *,
    tier_by_alias: Optional[Dict[str, str]] = None,
    top_k_per_tier: int = 2,
    control_alias: str = "gpt-6.2-astra",
) -> List[str]:
    """Rank Stage A arms by cost-per-passing-case and return top-k/tier plus control."""
    ranked = rank_arms(summaries)
    tier_map = tier_by_alias or {}
    counts: Dict[str, int] = {}
    selected: List[str] = []
    for arm in ranked:
        tier = tier_map.get(arm.model_alias, "default")
        if counts.get(tier, 0) < top_k_per_tier:
            selected.append(arm.model_alias)
            counts[tier] = counts.get(tier, 0) + 1
    if control_alias and control_alias not in selected and any(s.model_alias == control_alias for s in ranked):
        selected.append(control_alias)
    return selected


def evaluate_stage_b_gate(
    baseline_runs: Sequence[ScoredRun],
    candidate_runs: Sequence[ScoredRun],
    regression_pack_runs: Sequence[ScoredRun],
    *,
    gates: Optional[Dict[str, float]] = None,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> StageBGateResult:
    """Evaluate Stage B promotion gates including ECE, Brier, McNemar, scope-creep CI, and regression pack."""
    gate_cfg = gates if gates is not None else load_gates()
    base_summary = summarize_arm(baseline_runs, gates=gate_cfg)
    cand_summary = summarize_arm(
        candidate_runs,
        gates=gate_cfg,
        baseline_scope_creep_rate=base_summary.scope_creep_rate,
    )
    paired = compare_arms_paired(baseline_runs, candidate_runs, n_boot=n_boot, seed=seed)
    brier = brier_score(candidate_runs)
    creep_delta, creep_ci = scope_creep_delta_ci95(baseline_runs, candidate_runs, n_boot=n_boot, seed=seed)
    regression_passed = bool(regression_pack_runs) and all(r.layer0.status == "PASS" for r in regression_pack_runs)

    failed = list(cand_summary.failed_gates)
    if creep_ci[0] > 0.0 and "scope_creep_ci95" not in failed:
        failed.append("scope_creep_ci95")
    if not regression_passed:
        failed.append("claude_5_6_regression_pack")

    return StageBGateResult(
        baseline_alias=base_summary.model_alias,
        candidate_alias=cand_summary.model_alias,
        candidate_summary=cand_summary,
        paired_comparison=paired,
        brier_score=brier,
        scope_creep_delta=creep_delta,
        scope_creep_delta_ci95=creep_ci,
        regression_pack_passed=regression_passed,
        promotion_passed=not failed,
        failed_gates=failed,
    )
