"""Sprint 5 unit tests: Assurance Engine operational checks and 3-stage conjunctive promotion protocol."""

from lab.control_plane.assurance import (
    AssuranceEngine,
    BenchmarkMetrics,
    OperationalInput,
    PromotionRequest,
)
from lab.control_plane.contracts import Layer0Verdict


def test_operational_evaluation_enforces_authority_separation_and_grounding():
    engine = AssuranceEngine()

    # Shared authority must fail
    shared = engine.evaluate_operational(
        OperationalInput(
            run_id="R1",
            planner_authority_id="planner_a",
            evaluator_authority_id="planner_a",
            grounded_sources=("10-K-2026",),
            jsonlogic_version="pdil_v30.next.2026-11-25",
            evidence_score=0.92,
            provenance_sha256="a" * 64,
        )
    )
    assert not shared.passed
    assert "shared_planner_evaluator_authority" in shared.findings
    assert shared.summary.layer0_verdict == Layer0Verdict.FAIL

    # Independent & grounded passes
    ok = engine.evaluate_operational(
        OperationalInput(
            run_id="R2",
            planner_authority_id="planner_a",
            evaluator_authority_id="evaluator_b",
            grounded_sources=("10-K-2026",),
            jsonlogic_version="pdil_v30.next.2026-11-25",
            required_tools=("pdil_eval",),
            executed_tools=("pdil_eval",),
            evidence_score=0.92,
            requires_independent_verifier=True,
            independent_verification_complete=True,
            provenance_sha256="b" * 64,
        )
    )
    assert ok.passed
    assert ok.summary.layer0_verdict == Layer0Verdict.PASS
    assert ok.summary.evidence_status == "GROUNDED"


def test_gate1_component_floor_blocks_catastrophic_single_dimension():
    engine = AssuranceEngine()
    champ = BenchmarkMetrics(
        j1_correctness=0.80, j2_evidence_quality=0.80, j3_robustness=0.80, mean_tokens=10000, p95_latency_ms=4000
    )
    # High j1 and j2 give weighted Q = 0.45*0.99 + 0.35*0.99 + 0.20*0.40 = 0.872 > 0.75,
    # BUT j3_robustness = 0.40 < 0.70 floor!
    cand = BenchmarkMetrics(
        j1_correctness=0.99, j2_evidence_quality=0.99, j3_robustness=0.40, mean_tokens=9000, p95_latency_ms=3500
    )
    verdict = engine.evaluate_promotion(
        PromotionRequest(
            candidate_sha256="c1",
            champion_sha256="ch1",
            planner_authority_id="evo",
            evaluator_authority_id="assure",
            candidate=cand,
            champion=champ,
        )
    )
    assert verdict.decision == "REJECT"
    assert verdict.gate0_passed
    assert not verdict.gate1_passed
    assert any("j3_below_floor" in r for r in verdict.reasons)


def test_gate2_strict_pareto_for_efficiency_only_and_human_approval_for_protected():
    engine = AssuranceEngine()
    champ = BenchmarkMetrics(
        j1_correctness=0.85, j2_evidence_quality=0.85, j3_robustness=0.85, mean_tokens=10000, p95_latency_ms=4000
    )
    # Lower tokens but worse latency -> NOT strictly Pareto dominant
    non_pareto = BenchmarkMetrics(
        j1_correctness=0.85, j2_evidence_quality=0.85, j3_robustness=0.85, mean_tokens=8000, p95_latency_ms=4200
    )
    v_rej = engine.evaluate_promotion(
        PromotionRequest(
            candidate_sha256="c2",
            champion_sha256="ch1",
            planner_authority_id="evo",
            evaluator_authority_id="assure",
            candidate=non_pareto,
            champion=champ,
            claim_type="efficiency_only",
        )
    )
    assert v_rej.decision == "REJECT"
    assert not v_rej.gate2_passed

    # Strictly Pareto dominant + touches protected artifact -> requires human approval
    pareto = BenchmarkMetrics(
        j1_correctness=0.86, j2_evidence_quality=0.85, j3_robustness=0.85, mean_tokens=8000, p95_latency_ms=3500
    )
    v_pending = engine.evaluate_promotion(
        PromotionRequest(
            candidate_sha256="c3",
            champion_sha256="ch1",
            planner_authority_id="evo",
            evaluator_authority_id="assure",
            candidate=pareto,
            champion=champ,
            claim_type="efficiency_only",
            touches_protected_artifact=True,
            human_approved=False,
        )
    )
    assert v_pending.decision == "PENDING_HUMAN_APPROVAL"

    v_ok = engine.evaluate_promotion(
        PromotionRequest(
            candidate_sha256="c3",
            champion_sha256="ch1",
            planner_authority_id="evo",
            evaluator_authority_id="assure",
            candidate=pareto,
            champion=champ,
            claim_type="efficiency_only",
            touches_protected_artifact=True,
            human_approved=True,
        )
    )
    assert v_ok.decision == "PROMOTE"
