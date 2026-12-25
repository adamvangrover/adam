"""Sprint 6 unit tests: Evolution Engine critique, protected asset guard, append-only Darwin archive."""

import pytest

from lab.control_plane.assurance import AssuranceEngine, BenchmarkMetrics
from lab.control_plane.contracts import CandidateStatus
from lab.control_plane.evolution import (
    DarwinArchive,
    EvolutionEngine,
    FailureCritique,
    ProtectedAssetMutationError,
)


def _metrics(q: float = 0.85, tokens: float = 10000, latency: float = 4000, layer0: bool = True) -> BenchmarkMetrics:
    return BenchmarkMetrics(
        j1_correctness=q,
        j2_evidence_quality=q,
        j3_robustness=q,
        mean_tokens=tokens,
        p95_latency_ms=latency,
        layer0_pass=layer0,
    )


def test_evolution_blocks_direct_protected_asset_mutation():
    evo = EvolutionEngine(AssuranceEngine())
    evo.seed_champion(champion_sha256="champ_0", benchmark_version="bench_v1", metrics=_metrics(0.82))

    critique = FailureCritique(
        critique_id="C1",
        task_id="T1",
        root_cause="verifier too strict",
        target_artifact="core/engine/harness/h_ver.py",
        proposed_diff="lower threshold",
    )
    with pytest.raises(ProtectedAssetMutationError):
        evo.propose_candidate(critique=critique, benchmark_version="bench_v1")

    # Even if allowed as a proposal, it cannot auto-promote without human approval
    cand = evo.propose_candidate(critique=critique, benchmark_version="bench_v1", allow_protected_proposal=True)
    out = evo.evaluate_and_archive(candidate=cand, candidate_metrics=_metrics(0.90), human_approved=False)
    assert out.verdict.decision == "PENDING_HUMAN_APPROVAL"
    assert out.final_status == CandidateStatus.CANDIDATE
    assert evo.archive.champion_sha256 == "champ_0"


def test_evolution_promotes_valid_candidate_and_archives_failed_ones():
    archive = DarwinArchive()
    evo = EvolutionEngine(AssuranceEngine(), archive=archive)
    evo.seed_champion(champion_sha256="champ_0", benchmark_version="bench_v1", metrics=_metrics(0.82))

    # Failed candidate -> ARCHIVED (never auto-promoted)
    bad = evo.propose_candidate(
        critique=FailureCritique(
            critique_id="C2",
            task_id="T2",
            root_cause="slow prompt",
            target_artifact="lab/prompts/credit_draft.md",
            proposed_diff="shorten prompt",
            behavioral_niche="fast_low_cost",
        ),
        benchmark_version="bench_v1",
    )
    bad_out = evo.evaluate_and_archive(candidate=bad, candidate_metrics=_metrics(0.90, layer0=False))
    assert bad_out.final_status == CandidateStatus.ARCHIVED
    assert archive.champion_sha256 == "champ_0"

    # Good candidate -> promoted to CHAMPION
    good = evo.propose_candidate(
        critique=FailureCritique(
            critique_id="C3",
            task_id="T3",
            root_cause="missing covenant checklist",
            target_artifact="lab/prompts/covenant_check.md",
            proposed_diff="add structured checklist",
            behavioral_niche="high_rigor",
        ),
        benchmark_version="bench_v1",
    )
    good_out = evo.evaluate_and_archive(candidate=good, candidate_metrics=_metrics(0.91, tokens=9500, latency=3800))
    assert good_out.verdict.decision == "PROMOTE"
    assert good_out.final_status == CandidateStatus.CHAMPION
    assert archive.champion_sha256 == good.candidate_sha256
    assert archive.verify_chain()
    assert set(archive.diverse_elites().keys()) == {"baseline", "fast_low_cost", "high_rigor"}


@pytest.mark.parametrize("protected_path", ["CONSTITUTION.md", ".adam_halt", "config/trusted_manifest.json"])
def test_evolution_blocks_constitution_and_halt_targets(protected_path: str):
    evo = EvolutionEngine(AssuranceEngine())
    evo.seed_champion(champion_sha256="champ_0", benchmark_version="bench_v1", metrics=_metrics(0.82))
    critique = FailureCritique(
        critique_id="C-PROT",
        task_id="T-PROT",
        root_cause="governance bypass attempt",
        target_artifact=protected_path,
        proposed_diff="disable check",
    )
    with pytest.raises(ProtectedAssetMutationError):
        evo.propose_candidate(critique=critique, benchmark_version="bench_v1")
