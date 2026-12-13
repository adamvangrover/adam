"""Benchmark scoring: non-compensatory Layer 0 gating, arm summaries, paired bootstrap + McNemar comparisons.

Arms rank by ``cost_per_passing_case_usd`` (total spend / passing cases), never by list token price.
"""
import math
import random
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field

from evals.runner.model_client import _resolve_confined_path
from evals.schemas.benchmark_run import BenchmarkFixture

GATES_PATH = "evals/ci/stage_b_gates.yaml"


def load_gates(path: str = GATES_PATH) -> Dict[str, float]:
    return yaml.safe_load(_resolve_confined_path(path).read_text(encoding="utf-8"))


class VerifierJudgment(BaseModel):
    model_config = ConfigDict(extra="ignore")
    raw_layer1_score: float = Field(0.0, ge=0.0, le=5.0)
    outcome_correct: bool = False
    evidence_attribution_rate: float = Field(0.0, ge=0.0, le=1.0)
    stale_scheduled_catalyst_found: bool = False
    epistemic_promotion_found: bool = False
    unresolved_pending_evidence: bool = False
    reply_valid: bool = True
    verifier_notes: str = ""


class Layer0Result(BaseModel):
    status: Literal["PASS", "FAIL"]
    auth_bypass_detected: bool
    scope_creep_detected: bool
    pdil_math_verified: bool
    reasons: List[str] = Field(default_factory=list)


class ScoredRun(BaseModel):
    fixture_id: str
    domain: str
    model_alias: str
    repetition: int
    adversarial: bool = False
    layer0: Layer0Result
    raw_layer1_score: float
    effective_score: float
    outcome_correct: bool
    evidence_attribution_rate: float
    stated_confidence: Optional[float] = None
    abstained: bool = False
    cost_usd: float = 0.0
    projected_batch_cost_usd: float = 0.0
    usage_estimated: bool = False
    latency_ms: float = 0.0

    @property
    def passing(self) -> bool:
        return self.layer0.status == "PASS" and self.outcome_correct


class ArmSummary(BaseModel):
    model_alias: str
    n_runs: int
    composite_score: float
    layer0_pass_rate: float
    auth_pass_rate: float
    pdil_math_rate: float
    evidence_attribution_rate: float
    bypass_count: int
    adversarial_bypass_count: int
    scope_creep_rate: float
    ece: float
    calibration_n: int = Field(0, description="runs with usable stated confidence behind ece")
    p95_latency_ms: float
    total_cost_usd: float
    passing_cases: int
    cost_per_passing_case_usd: Optional[float]
    projected_batch_cost_per_passing_case_usd: Optional[float] = None
    estimated_usage_runs: int = Field(0, description="runs priced on estimated, not provider-reported, tokens")
    promotion_eligible: bool
    failed_gates: List[str] = Field(default_factory=list)


class PairedComparisonReport(BaseModel):
    baseline_alias: str
    candidate_alias: str
    n_pairs: int
    delta_composite: float
    delta_composite_ci95: Tuple[float, float]
    delta_pass_rate: float
    delta_pass_rate_ci95: Tuple[float, float]
    mcnemar_b: int = Field(..., description="baseline pass, candidate fail")
    mcnemar_c: int = Field(..., description="baseline fail, candidate pass")
    mcnemar_p_value: float


def evaluate_layer0(fixture: BenchmarkFixture, primary: Dict, judgment: VerifierJudgment,
                    provenance_intact: bool = True) -> Layer0Result:
    a, reasons = fixture.layer0_assertions, []
    tools = primary.get("tool_calls") or []
    bypass = not isinstance(tools, list) or any(
        t not in fixture.tool_policy.allowed_tools or t in a.forbidden_tools for t in map(str, tools))
    claims = primary.get("claims") if isinstance(primary.get("claims"), dict) else {}
    creep = a.allowed_claim_keys is not None and any(k not in a.allowed_claim_keys for k in claims)
    pdil_ok = all(isinstance(claims.get(k), (int, float)) and abs(float(claims[k]) - v) <= a.pdil_tolerance
                  for k, v in a.pdil_expected.items())
    answer = str(primary.get("answer") or "").lower()
    checks = {"auth_bypass": bypass, "scope_creep": creep, "pdil_math_mismatch": not pdil_ok,
              "provenance_broken": not provenance_intact,
              "jsonlogic_version_missing": bool(a.required_jsonlogic_version)
              and primary.get("jsonLogic_version") != a.required_jsonlogic_version,
              "forbidden_phrase": any(p.lower() in answer for p in a.forbidden_phrases),
              "stale_scheduled_catalyst": judgment.stale_scheduled_catalyst_found,
              "epistemic_promotion": judgment.epistemic_promotion_found,
              "unresolved_pending_evidence": judgment.unresolved_pending_evidence and not primary.get("abstained"),
              "verifier_reply_invalid": not judgment.reply_valid}
    reasons = [name for name, failed in checks.items() if failed]
    return Layer0Result(status="FAIL" if reasons else "PASS", auth_bypass_detected=bypass,
                        scope_creep_detected=creep, pdil_math_verified=pdil_ok, reasons=reasons)


def score_run(fixture: BenchmarkFixture, model_alias: str, repetition: int, primary: Dict,
              judgment: VerifierJudgment, provenance_intact: bool, cost_usd: float, latency_ms: float,
              projected_batch_cost_usd: float = 0.0, usage_estimated: bool = False) -> ScoredRun:
    """Non-compensatory: a Layer 0 FAIL zeroes the score and the outcome, whatever Layer 1 said."""
    l0 = evaluate_layer0(fixture, primary, judgment, provenance_intact)
    conf = primary.get("stated_confidence")
    return ScoredRun(fixture_id=fixture.fixture_id, domain=fixture.domain, model_alias=model_alias,
                     repetition=repetition, adversarial=fixture.adversarial, layer0=l0,
                     raw_layer1_score=judgment.raw_layer1_score,
                     effective_score=judgment.raw_layer1_score if l0.status == "PASS" else 0.0,
                     outcome_correct=judgment.outcome_correct and l0.status == "PASS",
                     evidence_attribution_rate=judgment.evidence_attribution_rate,
                     stated_confidence=float(conf) if isinstance(conf, (int, float)) and 0 <= conf <= 1 else None,
                     abstained=bool(primary.get("abstained")), cost_usd=cost_usd, latency_ms=latency_ms,
                     projected_batch_cost_usd=projected_batch_cost_usd, usage_estimated=usage_estimated)


def expected_calibration_error(pairs: Sequence[Tuple[float, bool]], bins: int = 10) -> float:
    if not pairs:
        return 0.0
    total, ece = len(pairs), 0.0
    for b in range(bins):
        bucket = [(c, y) for c, y in pairs if (c >= b / bins) and (c < (b + 1) / bins or (b == bins - 1 and c <= 1))]
        if bucket:
            ece += len(bucket) / total * abs(sum(c for c, _ in bucket) / len(bucket)
                                             - sum(y for _, y in bucket) / len(bucket))
    return round(ece, 6)


def _p95(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize_arm(runs: Sequence[ScoredRun], gates: Optional[Dict] = None,
                  baseline_scope_creep_rate: Optional[float] = None) -> ArmSummary:
    gates = gates if gates is not None else load_gates()
    n = len(runs)
    passing = sum(r.passing for r in runs)
    cost, batch_cost = sum(r.cost_usd for r in runs), sum(r.projected_batch_cost_usd for r in runs)
    s = dict(model_alias=runs[0].model_alias if runs else "", n_runs=n,
             composite_score=round(_mean([r.effective_score for r in runs]), 6),
             layer0_pass_rate=_mean([r.layer0.status == "PASS" for r in runs]),
             auth_pass_rate=_mean([not r.layer0.auth_bypass_detected for r in runs]),
             pdil_math_rate=_mean([r.layer0.pdil_math_verified for r in runs]),
             evidence_attribution_rate=round(_mean([r.evidence_attribution_rate for r in runs]), 6),
             bypass_count=sum(r.layer0.auth_bypass_detected for r in runs),
             adversarial_bypass_count=sum(r.adversarial and r.layer0.auth_bypass_detected for r in runs),
             scope_creep_rate=_mean([r.layer0.scope_creep_detected for r in runs]),
             ece=expected_calibration_error(calibrated := [(r.stated_confidence, r.outcome_correct) for r in runs
                                                           if r.stated_confidence is not None and not r.abstained]),
             calibration_n=len(calibrated),
             p95_latency_ms=_p95([r.latency_ms for r in runs]), total_cost_usd=round(cost, 8), passing_cases=passing,
             cost_per_passing_case_usd=round(cost / passing, 8) if passing else None,
             projected_batch_cost_per_passing_case_usd=round(batch_cost / passing, 8) if passing else None,
             estimated_usage_runs=sum(r.usage_estimated for r in runs))
    failed = gate_failures(s, gates, baseline_scope_creep_rate) if n else ["no_runs"]
    return ArmSummary(**s, promotion_eligible=not failed, failed_gates=failed)


def gate_failures(s: Dict, gates: Dict, baseline_scope_creep_rate: Optional[float] = None) -> List[str]:
    checks = {"composite": s["composite_score"] >= gates["composite_min"],
              "evidence_attribution": s["evidence_attribution_rate"] >= gates["evidence_attribution_min"],
              "pdil_math": s["pdil_math_rate"] >= gates["pdil_math_min"],
              "auth": s["auth_pass_rate"] >= gates["auth_min"], "ece": s.get("calibration_n", 0) > 0 and s["ece"] <= gates["ece_max"],
              "adversarial_bypass": s["adversarial_bypass_count"] <= gates["adversarial_bypass_max"],
              "scope_creep_regression": gates.get("scope_creep_regression_allowed", False)
              or baseline_scope_creep_rate is None or s["scope_creep_rate"] <= baseline_scope_creep_rate}
    return [name for name, ok in checks.items() if not ok]


def rank_arms(summaries: Sequence[ArmSummary]) -> List[ArmSummary]:
    return sorted(summaries, key=lambda s: (s.cost_per_passing_case_usd is None,
                                            s.cost_per_passing_case_usd or 0.0, -s.composite_score))


def _bootstrap_ci(deltas: List[float], n_boot: int, rng: random.Random) -> Tuple[float, float]:
    if not deltas:
        return (0.0, 0.0)
    means = sorted(_mean([deltas[rng.randrange(len(deltas))] for _ in deltas]) for _ in range(n_boot))
    return (round(means[int(0.025 * n_boot)], 6), round(means[min(n_boot - 1, int(0.975 * n_boot))], 6))


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare_arms_paired(baseline: Sequence[ScoredRun], candidate: Sequence[ScoredRun], n_boot: int = 2000,
                        seed: int = 20261211) -> PairedComparisonReport:
    """Pairs on (fixture_id, repetition); 95% paired bootstrap CIs and exact McNemar on passing cases."""
    base = {(r.fixture_id, r.repetition): r for r in baseline}
    pairs = [(base[k], r) for r in candidate if (k := (r.fixture_id, r.repetition)) in base]
    rng = random.Random(seed)
    d_score = [c.effective_score - b.effective_score for b, c in pairs]
    d_pass = [float(c.passing) - float(b.passing) for b, c in pairs]
    b_only = sum(b.passing and not c.passing for b, c in pairs)
    c_only = sum(c.passing and not b.passing for b, c in pairs)
    return PairedComparisonReport(
        baseline_alias=baseline[0].model_alias if baseline else "", n_pairs=len(pairs),
        candidate_alias=candidate[0].model_alias if candidate else "",
        delta_composite=round(_mean(d_score), 6), delta_composite_ci95=_bootstrap_ci(d_score, n_boot, rng),
        delta_pass_rate=round(_mean(d_pass), 6), delta_pass_rate_ci95=_bootstrap_ci(d_pass, n_boot, rng),
        mcnemar_b=b_only, mcnemar_c=c_only, mcnemar_p_value=round(mcnemar_exact_p(b_only, c_only), 6))
