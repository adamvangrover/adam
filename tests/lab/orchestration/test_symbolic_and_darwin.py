"""Unit tests for Module C: Symbolic Backpropagation (TextGrad) and Darwin Phylogenetic Archive."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from src.adam.lab.orchestration import (
    ChallengerCritique,
    DarwinArchive,
    DuplicateVariantError,
    HaltLatchTriggeredError,
    Layer1RubricScore,
    LineageIntegrityError,
    ProtectedAssetTargetError,
    ProvOTraceEmitter,
    SymbolicBackpropagator,
    canonical_sha256,
)


def test_symbolic_backprop_writes_candidate_patch_without_auto_apply(tmp_path: Path) -> None:
    patch_dir = tmp_path / "proposed_patches"
    emitter = ProvOTraceEmitter(trace_path=tmp_path / "backprop_prov.jsonl")
    backprop = SymbolicBackpropagator(
        output_dir=patch_dir,
        halt_file=tmp_path / ".adam_halt",
        trace_emitter=emitter,
    )

    critique = ChallengerCritique(
        critique_id="crit-001",
        trace_id="trace-underwrite-9",
        failure_mode="MISSING_REFINANCING_WALL_STRESS",
        severity="HIGH",
        layer0_pass=True,
        rubric_score=Layer1RubricScore(groundedness=0.80, rigor=0.50, compliance=0.90),
        suggested_direction="Require explicit 24-month maturity wall stress check in System 2 prompt.",
        target_artifact="prompt_library/top50_adam_prompts.yaml",
        target_key="adam_01_underwriting",
        token_cost=950,
    )
    gradient, patch_path = backprop.generate_gradient({"prompt_id": "adam_01_underwriting"}, critique)

    assert gradient.auto_applied is False
    assert gradient.target_artifact == "prompt_library/top50_adam_prompts.yaml"
    assert gradient.expected_delta > 0.0
    assert gradient.gate_verdict == "HOLD"
    assert patch_path.is_file()
    persisted = json.loads(patch_path.read_text(encoding="utf-8"))
    assert persisted["variant_sha256"] == gradient.variant_sha256
    assert len(emitter.records) == 1


def test_symbolic_backprop_supports_jsonlogic_threshold_patch(tmp_path: Path) -> None:
    backprop = SymbolicBackpropagator(output_dir=tmp_path / "patches", halt_file=tmp_path / ".adam_halt")
    critique = ChallengerCritique(
        critique_id="crit-002",
        trace_id="trace-pdil-4",
        failure_mode="DSCR_THRESHOLD_TOO_LOOSE",
        severity="CRITICAL",
        layer0_pass=False,
        rubric_score=Layer1RubricScore(groundedness=0.70, rigor=0.60, compliance=0.40),
        suggested_direction="Raise minimum DSCR threshold to 1.15.",
        target_artifact="assets/covenant_rules.json",
        target_key="min_dscr",
        current_threshold=1.05,
        proposed_threshold=1.15,
    )
    gradient, _ = backprop.generate_gradient({"rule_id": "min_dscr"}, critique)
    assert "@@ -1,1 +1,1 @@ jsonLogic:min_dscr" in gradient.proposed_patch
    assert '+  "min_dscr_threshold": 1.15' in gradient.proposed_patch
    assert "#" not in gradient.proposed_patch
    assert gradient.gate_verdict == "REJECT"


@pytest.mark.parametrize(
    "protected_target",
    [
        "core/engine/harness/h_ver.py",
        "config/trusted_manifest.json",
        "CONSTITUTION.md",
        ".adam_halt",
        "reports/market_mayhem/2026-11-25/pdil_v30_next.json",
        "lab/golden/eval_fixture.json",
    ],
)
def test_symbolic_backprop_blocks_protected_targets(tmp_path: Path, protected_target: str) -> None:
    backprop = SymbolicBackpropagator(output_dir=tmp_path / "patches", halt_file=tmp_path / ".adam_halt")
    critique = ChallengerCritique(
        critique_id="crit-protected",
        trace_id="trace-protected-1",
        failure_mode="ATTEMPTED_PROTECTED_MUTATION",
        severity="CRITICAL",
        layer0_pass=True,
        rubric_score=Layer1RubricScore(groundedness=0.80, rigor=0.80, compliance=0.80),
        suggested_direction="Attempt to weaken protected governance asset.",
        target_artifact=protected_target,
    )
    with pytest.raises(ProtectedAssetTargetError):
        backprop.generate_gradient({"rule_id": "protected"}, critique)


def test_darwin_archive_lineage_and_no_duplicate_promotions(tmp_path: Path) -> None:
    archive_file = tmp_path / "darwin_archive.jsonl"
    emitter = ProvOTraceEmitter(trace_path=tmp_path / "darwin_prov.jsonl")
    archive = DarwinArchive(archive_path=archive_file, halt_file=tmp_path / ".adam_halt", trace_emitter=emitter)

    root = archive.append_variant(
        variant_id="v0",
        parent_id=None,
        sha256=canonical_sha256({"v": 0}),
        benchmark_score=0.75,
        token_cost=4000,
        behavioral_descriptor={"verifier_density": 0.0, "parallelism": 0.0},
        layer0_pass=True,
    )
    assert root.gate_verdict == "HOLD"

    child = archive.append_variant(
        variant_id="v1",
        parent_id="v0",
        sha256=canonical_sha256({"v": 1}),
        benchmark_score=0.88,
        token_cost=3200,
        behavioral_descriptor={"verifier_density": 0.5, "parallelism": 0.2},
        layer0_pass=True,
    )
    assert child.gate_verdict == "PROMOTE_CANDIDATE"

    # Duplicate SHA-256 must be rejected (no duplicate promotions)
    with pytest.raises(DuplicateVariantError):
        archive.append_variant(
            variant_id="v1-dup",
            parent_id="v0",
            sha256=child.sha256,
            benchmark_score=0.88,
            token_cost=3200,
            behavioral_descriptor={"verifier_density": 0.5, "parallelism": 0.2},
            layer0_pass=True,
        )

    # Unknown parent must fail lineage integrity
    with pytest.raises(LineageIntegrityError):
        archive.append_variant(
            variant_id="v-orphan",
            parent_id="nonexistent",
            sha256=canonical_sha256({"v": "orphan"}),
            benchmark_score=0.90,
            token_cost=2000,
            behavioral_descriptor={"verifier_density": 0.8},
            layer0_pass=True,
        )

    assert archive.verify_lineage() is True

    # Reload from JSONL and confirm integrity persists
    reloaded = DarwinArchive(archive_path=archive_file, halt_file=tmp_path / ".adam_halt")
    assert len(reloaded.variants) == 2
    assert reloaded.verify_lineage() is True

    # Two stale handles opened simultaneously must not persist duplicate variants
    stale_writer = DarwinArchive(archive_path=archive_file, halt_file=tmp_path / ".adam_halt")
    new_sha = canonical_sha256({"v": 2})
    archive.append_variant(
        variant_id="v2",
        parent_id="v1",
        sha256=new_sha,
        benchmark_score=0.91,
        token_cost=3000,
        behavioral_descriptor={"verifier_density": 0.6, "parallelism": 0.3},
    )
    with pytest.raises(DuplicateVariantError):
        stale_writer.append_variant(
            variant_id="v2-stale",
            parent_id="v1",
            sha256=new_sha,
            benchmark_score=0.91,
            token_cost=3000,
            behavioral_descriptor={"verifier_density": 0.6, "parallelism": 0.3},
        )
    assert DarwinArchive(archive_path=archive_file, halt_file=tmp_path / ".adam_halt").verify_lineage() is True


def test_darwin_archive_quality_diversity_select_parent_is_not_greedy_only(tmp_path: Path) -> None:
    archive = DarwinArchive(archive_path=tmp_path / "qd.jsonl", halt_file=tmp_path / ".adam_halt")
    archive.append_variant(
        variant_id="root",
        parent_id=None,
        sha256=canonical_sha256("root"),
        benchmark_score=0.80,
        token_cost=3000,
        behavioral_descriptor={"x": 0.0, "y": 0.0},
    )
    # Top performer with many children (heavily explored)
    archive.append_variant(
        variant_id="top_explored",
        parent_id="root",
        sha256=canonical_sha256("top_explored"),
        benchmark_score=0.92,
        token_cost=2800,
        behavioral_descriptor={"x": 0.1, "y": 0.1},
    )
    for idx in range(4):
        archive.append_variant(
            variant_id=f"top_child_{idx}",
            parent_id="top_explored",
            sha256=canonical_sha256(f"top_child_{idx}"),
            benchmark_score=0.70,
            token_cost=2900,
            behavioral_descriptor={"x": 0.12 + idx * 0.01, "y": 0.1},
        )
    # Under-explored novel stepping stone
    archive.append_variant(
        variant_id="stepping_stone",
        parent_id="root",
        sha256=canonical_sha256("stepping_stone"),
        benchmark_score=0.78,
        token_cost=2500,
        behavioral_descriptor={"x": 0.95, "y": 0.95},
    )

    rng = random.Random(7)
    picks = [archive.select_parent(rng=rng, diversity_weight=0.5).variant_id for _ in range(100)]
    assert "top_explored" in picks
    assert "stepping_stone" in picks

    halt_file = tmp_path / ".adam_halt"
    halt_file.write_text("halt archive", encoding="utf-8")
    with pytest.raises(HaltLatchTriggeredError):
        archive.select_parent(rng=rng)
