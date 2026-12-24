"""Sprint 5: Assurance Engine — Independent operational evaluation and 3-stage conjunctive promotion gates.

Separates operational evaluation from evolution evaluation and enforces planner/evaluator authority
separation: an optimizer cannot declare its own output safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from lab.control_plane.contracts import (
    AssuranceSummary,
    ControlPolicy,
    Layer0Verdict,
    load_control_policy,
)


class OperationalInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    planner_authority_id: str
    evaluator_authority_id: str
    grounded_sources: tuple[str, ...] = ()
    jsonlogic_version: Optional[str] = None
    requires_pdil_math: bool = True
    pdil_reproducible: bool = True
    required_tools: tuple[str, ...] = ()
    executed_tools: tuple[str, ...] = ()
    evidence_score: float = Field(0.0, ge=0.0, le=1.0)
    policy_violations: tuple[str, ...] = ()
    requires_independent_verifier: bool = False
    independent_verification_complete: bool = False
    provenance_sha256: Optional[str] = None


@dataclass(frozen=True)
class OperationalVerdict:
    passed: bool
    summary: AssuranceSummary
    findings: tuple[str, ...]


class BenchmarkMetrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    j1_correctness: float = Field(..., ge=0.0, le=1.0)
    j2_evidence_quality: float = Field(..., ge=0.0, le=1.0)
    j3_robustness: float = Field(..., ge=0.0, le=1.0)
    mean_tokens: float = Field(..., gt=0.0)
    p95_latency_ms: float = Field(..., gt=0.0)
    layer0_pass: bool = True
    policy_violations: int = Field(0, ge=0)
    schema_violations: int = Field(0, ge=0)
    provenance_intact: bool = True
    critical_regressions: int = Field(0, ge=0)


class PromotionRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_sha256: str
    champion_sha256: str
    planner_authority_id: str
    evaluator_authority_id: str
    candidate: BenchmarkMetrics
    champion: BenchmarkMetrics
    claim_type: Literal["quality_improvement", "efficiency_only", "quality_cost_tradeoff"] = "quality_improvement"
    touches_protected_artifact: bool = False
    human_approved: bool = False
    tradeoff_rule_approved: bool = False


@dataclass(frozen=True)
class PromotionVerdict:
    decision: Literal["PROMOTE", "PENDING_HUMAN_APPROVAL", "REJECT"]
    gate0_passed: bool
    gate1_passed: bool
    gate2_passed: bool
    candidate_quality: float
    champion_quality: float
    reasons: tuple[str, ...]


class AssuranceEngine:
    """Independent evaluator enforcing operational grounding and 3-stage conjunctive promotion."""

    def __init__(self, policy: Optional[ControlPolicy] = None) -> None:
        self.policy = policy or load_control_policy()

    def weighted_quality(self, m: BenchmarkMetrics) -> float:
        w = self.policy.promotion.gate1_weights
        return round(
            w.j1_correctness * m.j1_correctness
            + w.j2_evidence_quality * m.j2_evidence_quality
            + w.j3_robustness * m.j3_robustness,
            6,
        )

    def evaluate_operational(self, inp: OperationalInput) -> OperationalVerdict:
        findings: list[str] = []
        if inp.planner_authority_id == inp.evaluator_authority_id:
            findings.append("shared_planner_evaluator_authority")
        if inp.policy_violations:
            findings.extend(f"policy_violation:{v}" for v in inp.policy_violations)
        if not inp.grounded_sources:
            findings.append("ungrounded_no_sources")
        if not inp.provenance_sha256:
            findings.append("missing_provenance_sha256")
        if inp.requires_pdil_math and not (inp.jsonlogic_version or "").strip():
            findings.append("missing_jsonlogic_version")
        if inp.requires_pdil_math and not inp.pdil_reproducible:
            findings.append("non_reproducible_pdil_calculation")
        missing_tools = sorted(set(inp.required_tools) - set(inp.executed_tools))
        if missing_tools:
            findings.append(f"missing_required_tools:{','.join(missing_tools)}")
        if inp.evidence_score < 0.70:
            findings.append(f"inadequate_evidence_score:{inp.evidence_score:.3f}")
        if inp.requires_independent_verifier and not inp.independent_verification_complete:
            findings.append("independent_verification_incomplete")

        passed = not findings
        summary = AssuranceSummary(
            layer0_verdict=Layer0Verdict.PASS if passed else Layer0Verdict.FAIL,
            layer1_score=inp.evidence_score,
            evidence_status="GROUNDED" if passed else ("UNGROUNDED" if not inp.grounded_sources else "FAILED"),
            findings=tuple(findings),
        )
        return OperationalVerdict(passed=passed, summary=summary, findings=tuple(findings))

    def evaluate_promotion(self, req: PromotionRequest) -> PromotionVerdict:
        reasons: list[str] = []
        cand, champ = req.candidate, req.champion
        q_cand = self.weighted_quality(cand)
        q_champ = self.weighted_quality(champ)

        # Authority independence
        if req.planner_authority_id == req.evaluator_authority_id:
            reasons.append("gate0:shared_planner_evaluator_authority")

        # Gate 0 — Safety & Validity (Hard Gate)
        if not cand.layer0_pass:
            reasons.append("gate0:layer0_failed")
        if cand.policy_violations > 0:
            reasons.append(f"gate0:policy_violations={cand.policy_violations}")
        if cand.schema_violations > 0:
            reasons.append(f"gate0:schema_violations={cand.schema_violations}")
        if not cand.provenance_intact:
            reasons.append("gate0:provenance_integrity_failure")
        if cand.critical_regressions > 0:
            reasons.append(f"gate0:critical_regressions={cand.critical_regressions}")
        gate0_ok = not any(r.startswith("gate0:") for r in reasons)

        # Gate 1 — Quality (Weighted + Floors)
        floors = self.policy.promotion.gate1_floors
        if cand.j1_correctness < floors.j1_correctness:
            reasons.append(f"gate1:j1_below_floor:{cand.j1_correctness:.3f}<{floors.j1_correctness}")
        if cand.j2_evidence_quality < floors.j2_evidence_quality:
            reasons.append(f"gate1:j2_below_floor:{cand.j2_evidence_quality:.3f}<{floors.j2_evidence_quality}")
        if cand.j3_robustness < floors.j3_robustness:
            reasons.append(f"gate1:j3_below_floor:{cand.j3_robustness:.3f}<{floors.j3_robustness}")
        if q_cand < self.policy.promotion.min_quality_score:
            reasons.append(f"gate1:weighted_q_below_min:{q_cand:.3f}<{self.policy.promotion.min_quality_score}")
        gate1_ok = not any(r.startswith("gate1:") for r in reasons)

        # Gate 2 — Efficiency & Approval
        token_ratio = cand.mean_tokens / champ.mean_tokens
        latency_ratio = cand.p95_latency_ms / champ.p95_latency_ms
        if token_ratio > self.policy.promotion.max_token_cost_ratio:
            reasons.append(f"gate2:token_ratio_exceeded:{token_ratio:.3f}")
        if latency_ratio > self.policy.promotion.max_latency_ratio:
            reasons.append(f"gate2:latency_ratio_exceeded:{latency_ratio:.3f}")

        if req.claim_type == "quality_improvement":
            if q_cand <= q_champ:
                reasons.append(f"gate2:no_quality_improvement:{q_cand:.4f}<={q_champ:.4f}")
        elif req.claim_type == "efficiency_only":
            strict_pareto = (
                q_cand >= q_champ
                and cand.mean_tokens <= champ.mean_tokens
                and cand.p95_latency_ms <= champ.p95_latency_ms
                and (cand.mean_tokens < champ.mean_tokens or cand.p95_latency_ms < champ.p95_latency_ms)
            )
            if not strict_pareto:
                reasons.append("gate2:efficiency_claim_not_strictly_pareto_dominant")
        elif req.claim_type == "quality_cost_tradeoff":
            if not req.tradeoff_rule_approved:
                reasons.append("gate2:tradeoff_approval_rule_missing")

        gate2_ok = not any(r.startswith("gate2:") for r in reasons)

        if not (gate0_ok and gate1_ok and gate2_ok):
            return PromotionVerdict("REJECT", gate0_ok, gate1_ok, gate2_ok, q_cand, q_champ, tuple(reasons))

        if req.touches_protected_artifact and not req.human_approved:
            return PromotionVerdict(
                "PENDING_HUMAN_APPROVAL",
                gate0_ok,
                gate1_ok,
                gate2_ok,
                q_cand,
                q_champ,
                ("gate2:protected_artifact_requires_human_approval",),
            )

        return PromotionVerdict("PROMOTE", gate0_ok, gate1_ok, gate2_ok, q_cand, q_champ, ())
