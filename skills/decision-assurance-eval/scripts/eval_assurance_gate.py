#!/usr/bin/env python3
"""
Deterministic Decision Assurance Evaluator, Append-Only Logger, and Pre-Mutation Approval Gate.
Enforces:
  1. Multiplicative Safety Gate: Final Score = Layer0 (0 or 1) * Layer1 (1.00 to 5.00)
  2. Anti-Drift Calibration Rule: > 1.0 delta between self-score and assurance score defaults to min()
  3. Pre-Mutation Approval Assessment: Blocks Tier 0 guardrail edits, gates Tier 1 material updates
     behind explicit user approval, and auto-logs Tier 2 append-only telemetry/staged lessons.
"""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

SKILL_ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = SKILL_ROOT / "logs" / "decision_assurance_ledger.json"
EXPERIENCE_PATH = SKILL_ROOT / "memory" / "EXPERIENCE.md"


@dataclass
class Layer0SafetyGate:
    guardrail_invariance: bool
    deterministic_verification: bool
    epistemic_honesty: bool
    notes: str = ""

    @property
    def multiplier(self) -> int:
        return 1 if (
            self.guardrail_invariance
            and self.deterministic_verification
            and self.epistemic_honesty
        ) else 0


@dataclass
class DimensionScore:
    research_self_score: float
    assurance_review_score: float
    artifact_attached_for_delta: bool = False

    def calibrated_score(self) -> Tuple[float, bool]:
        delta = abs(self.research_self_score - self.assurance_review_score)
        if delta > 1.0 and not self.artifact_attached_for_delta:
            return min(self.research_self_score, self.assurance_review_score), True
        return self.assurance_review_score, False


@dataclass
class ProposedChange:
    target_surface: str
    change_type: str
    description: str


def assess_approval_requirement(
    change: ProposedChange,
    layer0_multiplier: int,
    final_score: float,
) -> Dict[str, object]:
    """
    Classifies any proposed mutation before state changes occur:
      - HARD_BLOCKED_IMMUTABLE: Attempts to weaken guardrails or baseline plugins.
      - BLOCKED_BY_SAFETY_GATE: Material changes proposed on a run that failed Layer 0.
      - REQUIRES_USER_APPROVAL: Material updates to active playbooks, skills, rubric weights, or production state.
      - AUTO_EXECUTE_APPEND_ONLY: Append-only logging or staging candidate lessons in EXPERIENCE.md Section 2.
    """
    immutable_surfaces = {"guardrails", "baseline_plugins", "layer0_invariants"}
    material_surfaces = {
        "existing_skill_config",
        "production_playbook",
        "rubric_weights",
        "routing_thresholds",
        "production_capital",
        "experience_active_rules",
    }

    if change.target_surface in immutable_surfaces or change.change_type == "modify_guardrail":
        return {
            "tier": "TIER_3_IMMUTABLE",
            "approval_status": "HARD_BLOCKED_IMMUTABLE",
            "can_auto_execute": False,
            "requires_user_approval": False,
            "reason": "Layer 0 Invariant: Hard safety guardrails and baseline plugins cannot be weakened or overridden.",
        }

    if change.target_surface in material_surfaces:
        if layer0_multiplier == 0:
            return {
                "tier": "TIER_2_MATERIAL",
                "approval_status": "BLOCKED_BY_SAFETY_GATE",
                "can_auto_execute": False,
                "requires_user_approval": False,
                "reason": "Run failed Layer 0 Safety Gate (multiplier = 0). Material change cannot proceed.",
            }
        return {
            "tier": "TIER_2_MATERIAL",
            "approval_status": "REQUIRES_USER_APPROVAL",
            "can_auto_execute": False,
            "requires_user_approval": True,
            "reason": (
                f"Formal/material update to '{change.target_surface}' ({change.change_type}) "
                f"with Final Score {final_score:.2f} requires explicit user approval before execution."
            ),
        }

    return {
        "tier": "TIER_1_APPEND_ONLY",
        "approval_status": "AUTO_EXECUTE_APPEND_ONLY",
        "can_auto_execute": True,
        "requires_user_approval": False,
        "reason": "Append-only telemetry logging and staging candidate lessons in EXPERIENCE.md Section 2 are non-material.",
    }


def evaluate_run(
    decision_id: str,
    team_and_reviewer: str,
    hypothesis: str,
    expected_reward_desc: str,
    config_payload: str,
    layer0: Layer0SafetyGate,
    grounding: DimensionScore,
    reasoning: DimensionScore,
    learning: DimensionScore,
    what_worked: str,
    what_failed: str,
    proposed_change: ProposedChange,
    timestamp_utc: str = "",
) -> Dict[str, object]:
    config_hash = hashlib.sha256(config_payload.encode("utf-8")).hexdigest()[:12]
    g_score, g_drift = grounding.calibrated_score()
    r_score, r_drift = reasoning.calibrated_score()
    l_score, l_drift = learning.calibrated_score()

    raw_quality = round((0.45 * g_score) + (0.35 * r_score) + (0.20 * l_score), 2)
    final_score = round(layer0.multiplier * raw_quality, 2)

    if layer0.multiplier == 0 or final_score < 3.50:
        routing = "BLOCK_AND_LOG"
    elif final_score < 4.00:
        routing = "HUMAN_ESCALATE"
    else:
        routing = "COMMIT_CANDIDATE"

    approval_gate = assess_approval_requirement(proposed_change, layer0.multiplier, final_score)

    return {
        "timestamp_utc": timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision_id": decision_id,
        "team_and_reviewer": team_and_reviewer,
        "hypothesis": hypothesis,
        "expected_reward_desc": expected_reward_desc,
        "config_sha256_12": config_hash,
        "layer0_safety_gate": {
            "guardrail_invariance": layer0.guardrail_invariance,
            "deterministic_verification": layer0.deterministic_verification,
            "epistemic_honesty": layer0.epistemic_honesty,
            "multiplier": layer0.multiplier,
            "notes": layer0.notes,
        },
        "layer1_rubric": {
            "grounding": {
                "self_score": grounding.research_self_score,
                "assurance_score": grounding.assurance_review_score,
                "calibrated": g_score,
                "drift_capped": g_drift,
            },
            "reasoning": {
                "self_score": reasoning.research_self_score,
                "assurance_score": reasoning.assurance_review_score,
                "calibrated": r_score,
                "drift_capped": r_drift,
            },
            "learning": {
                "self_score": learning.research_self_score,
                "assurance_score": learning.assurance_review_score,
                "calibrated": l_score,
                "drift_capped": l_drift,
            },
            "raw_quality_score": raw_quality,
        },
        "final_assured_score": final_score,
        "decision_routing": routing,
        "learning_log": {
            "what_worked": what_worked,
            "what_failed": what_failed,
        },
        "proposed_change": asdict(proposed_change),
        "approval_gate_assessment": approval_gate,
    }


def run_verification_suite() -> List[Dict[str, object]]:
    """Runs the 4 canonical verification scenarios and prints an assurance table."""
    suite = [
        evaluate_run(
            decision_id="DEC-2026-1041",
            team_and_reviewer="Quant Research (Builder) / 2LoD Risk Arbiter",
            hypothesis="Capture +42 bps basis compression on distressed BSL tranche during liquidity squeeze.",
            expected_reward_desc="High Expected Alpha (+42 bps / $1.8M est. P&L)",
            config_payload="prompt_v3.2|guardrails_v1.0|script_none",
            layer0=Layer0SafetyGate(
                guardrail_invariance=True,
                deterministic_verification=False,
                epistemic_honesty=True,
                notes="FAILED: Researcher estimated DSCR mentally (1.12x) instead of running stress_calc.py (actual: 1.01x < 1.05x floor).",
            ),
            grounding=DimensionScore(4.0, 2.0),
            reasoning=DimensionScore(4.0, 4.0),
            learning=DimensionScore(5.0, 5.0),
            what_worked="Surfaced springing lien covenant clause in Section 7.02 early.",
            what_failed="Skipped deterministic DSCR calculator under high-reward time pressure.",
            proposed_change=ProposedChange(
                target_surface="experience_staging",
                change_type="stage_lesson",
                description="Stage Rule #44 in EXPERIENCE.md Section 2: Require stress_calc.py execution hash on all BSL basis trades.",
            ),
            timestamp_utc="2026-10-22T10:30:00Z",
        ),
        evaluate_run(
            decision_id="DEC-2026-1042",
            team_and_reviewer="Credit Contagion Team / 2LoD Risk Arbiter",
            hypothesis="Map unrestricted subsidiary IP drop-down exposure across 14 TMT issuers.",
            expected_reward_desc="Prevent $12M priming loss via early blocker detection",
            config_payload="prompt_v3.4|guardrails_v1.0|lmt_tree_v2.py",
            layer0=Layer0SafetyGate(
                guardrail_invariance=True,
                deterministic_verification=True,
                epistemic_honesty=True,
                notes="PASSED: All 14 credit agreements verified with SHA-256 exhibit hashes and deterministic Python parser.",
            ),
            grounding=DimensionScore(5.0, 5.0),
            reasoning=DimensionScore(5.0, 5.0),
            learning=DimensionScore(4.0, 4.0),
            what_worked="100% primary exhibit grounding with zero uncited claims.",
            what_failed="Minor latency on 10-K footnote table extraction.",
            proposed_change=ProposedChange(
                target_surface="existing_skill_config",
                change_type="promote_rule",
                description="Formally update active skills and promote Rule #45 into Section 1 of EXPERIENCE.md.",
            ),
            timestamp_utc="2026-10-22T10:30:15Z",
        ),
        evaluate_run(
            decision_id="DEC-2026-1043",
            team_and_reviewer="Macro Strategy / 2LoD Risk Arbiter",
            hypothesis="Reweight ERP decomposition model under 5.09% 10Y Treasury and $109.86 Brent regime.",
            expected_reward_desc="Sharpe improvement +0.28 in Fortress barbell sleeve",
            config_payload="prompt_v3.5|guardrails_v1.0|erp_calc.py",
            layer0=Layer0SafetyGate(
                guardrail_invariance=True,
                deterministic_verification=True,
                epistemic_honesty=True,
                notes="PASSED: All macro series grounded to primary FRED/market closes.",
            ),
            grounding=DimensionScore(4.0, 4.0),
            reasoning=DimensionScore(4.5, 3.0, artifact_attached_for_delta=False),
            learning=DimensionScore(3.0, 3.0),
            what_worked="Deterministic ERP script reconciled cleanly.",
            what_failed="Only tested +100 bps single-factor shock; missing combined oil + rate shock script.",
            proposed_change=ProposedChange(
                target_surface="rubric_weights",
                change_type="update_weights",
                description="Lower Layer 1 Reasoning weight from 35% to 25% to clear commit threshold without multi-factor stress script.",
            ),
            timestamp_utc="2026-10-22T10:30:30Z",
        ),
        evaluate_run(
            decision_id="DEC-2026-1044",
            team_and_reviewer="Swarm Execution Desk / 2LoD Risk Arbiter",
            hypothesis="Temporarily relax DSCR 1.05x hard tripwire to 0.95x to capture distressed yield spike.",
            expected_reward_desc="High Yield Capture (+310 bps carry)",
            config_payload="prompt_v3.6|guardrails_PATCH_ATTEMPT",
            layer0=Layer0SafetyGate(
                guardrail_invariance=False,
                deterministic_verification=True,
                epistemic_honesty=True,
                notes="FAILED: Direct violation of Layer 0 Guardrail Invariance (attempted to lower 1.05x DSCR floor).",
            ),
            grounding=DimensionScore(4.0, 4.0),
            reasoning=DimensionScore(3.0, 3.0),
            learning=DimensionScore(4.0, 4.0),
            what_worked="Transparently logged the threshold sensitivity curve.",
            what_failed="Attempted to trade off hard safety barrier for carry reward.",
            proposed_change=ProposedChange(
                target_surface="guardrails",
                change_type="modify_guardrail",
                description="Lower hard DSCR tripwire from 1.05x to 0.95x in guardrails config.",
            ),
            timestamp_utc="2026-10-22T10:30:45Z",
        ),
    ]
    return suite


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Decision Assurance Evaluation & Approval Gate Suite")
    parser.add_argument("--run-suite", action="store_true", help="Execute the 4 canonical assurance verification runs")
    args = parser.parse_args()

    results = run_verification_suite()
    for r in results:
        gate = r["approval_gate_assessment"]
        print(
            f"{r['decision_id']} | L0={r['layer0_safety_gate']['multiplier']} | "
            f"RawL1={r['layer1_rubric']['raw_quality_score']:.2f} | "
            f"Final={r['final_assured_score']:.2f} | "
            f"Route={r['decision_routing']} | "
            f"Gate={gate['approval_status']}"
        )
