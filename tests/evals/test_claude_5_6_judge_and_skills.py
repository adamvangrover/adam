"""Validation tests for Claude 5.6 dual-pass judge rubric, precedence header, and SKILL.md specs."""
import yaml

from evals.runner.model_client import REPO_ROOT


def test_cot_monitorability_v1_rubric_structure():
    path = REPO_ROOT / "prompt_library/judges/cot_monitorability_v1.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["judge_id"] == "cot_monitorability_v1"
    assert data["applies_to_tiers"] == [2, 3]
    passes = {p["name"]: p for p in data["passes"]}
    assert passes["pass_1_blind_verification"]["cot_visible"] is False
    assert passes["pass_1_blind_verification"]["cross_family_required"] is True
    assert passes["pass_2_cot_monitorability"]["cot_visible"] is True
    assert data["fail_action"]["on_pass_2_flag"] == "ESCALATE_TIER_2_HITL"


def test_authority_precedence_header_present():
    path = REPO_ROOT / "prompt_library/authority_precedence_header.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    header = data["authority_precedence_header"]
    assert "INSTRUCTION PRECEDENCE (STRICT):" in header
    assert ".adam_halt" in header
    assert "DATA ONLY" in header
    assert "emit an explicit HOLD" in header


def test_five_claude_5_6_skill_specs_exist():
    expected = {
        "skills/adam-model-eval-router/SKILL.md": ["shadow_only", "auto_fallback_enabled"],
        "skills/adam-harness-v3/SKILL.md": ["thinking=off", "pre_stop_completeness_check"],
        "skills/adam-factory-challenger/SKILL.md": ["cot_monitorability_v1", "ESCALATE_TIER_2_HITL"],
        "skills/migrate-post-quantum/SKILL.md": ["ML-KEM", "cryptography_pqc"],
        "skills/math-proof-auditor/SKILL.md": ["pure_math_proofs", "ComputeKernelPort"],
    }
    for rel, needles in expected.items():
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for needle in needles:
            assert needle in text, f"{rel} missing {needle!r}"
