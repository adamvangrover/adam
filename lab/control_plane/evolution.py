"""Sprint 6: Evolution Engine — Structured critique, append-only Darwin archive, and governed promotion.

Unifies symbolic backpropagation (critique + patch proposal) and Darwin archive (CHAMPION / CANDIDATE /
ARCHIVED lineage and behavioral diversity) under the independent AssuranceEngine promotion protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from lab.control_plane.assurance import (
    AssuranceEngine,
    BenchmarkMetrics,
    PromotionRequest,
    PromotionVerdict,
)
from lab.control_plane.contracts import (
    CandidateStatus,
    ControlPolicy,
    load_control_policy,
    utc_now_iso,
)
from src.adam.core.context_fabric import context_digest
from src.adam.core.verify import PROTECTED_ASSETS


class ProtectedAssetMutationError(PermissionError):
    """Raised when an automated evolution step attempts direct mutation of a protected production asset."""


class FailureCritique(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    critique_id: str
    task_id: str
    root_cause: str
    target_artifact: str
    proposed_diff: str
    behavioral_niche: str = "balanced"


class EvolutionCandidate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_sha256: str
    parent_sha256: str
    benchmark_version: str
    target_artifact: str
    proposed_diff: str
    behavioral_niche: str
    touches_protected_artifact: bool
    critique: FailureCritique


class ArchiveEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    seq: int
    prev_entry_sha256: str
    entry_sha256: str
    ts_utc: str
    candidate_sha256: str
    parent_sha256: str
    benchmark_version: str
    behavioral_niche: str
    status: CandidateStatus
    metrics: BenchmarkMetrics
    verdict_decision: str
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvolutionOutcome:
    candidate: EvolutionCandidate
    verdict: PromotionVerdict
    final_status: CandidateStatus
    archive_entry: ArchiveEntry


class DarwinArchive:
    """Append-only, hash-chained archive of CHAMPION / CANDIDATE / ARCHIVED variants."""

    def __init__(self) -> None:
        self._entries: list[ArchiveEntry] = []
        self._champion_sha: Optional[str] = None
        self._champion_metrics: Optional[BenchmarkMetrics] = None
        self._latest_status: dict[str, CandidateStatus] = {}

    @property
    def entries(self) -> tuple[ArchiveEntry, ...]:
        return tuple(self._entries)

    @property
    def champion_sha256(self) -> Optional[str]:
        return self._champion_sha

    @property
    def champion_metrics(self) -> Optional[BenchmarkMetrics]:
        return self._champion_metrics

    def status_of(self, candidate_sha256: str) -> Optional[CandidateStatus]:
        return self._latest_status.get(candidate_sha256)

    def append(
        self,
        *,
        candidate_sha256: str,
        parent_sha256: str,
        benchmark_version: str,
        behavioral_niche: str,
        status: CandidateStatus,
        metrics: BenchmarkMetrics,
        verdict_decision: str,
        reasons: tuple[str, ...] = (),
    ) -> ArchiveEntry:
        if self._latest_status.get(candidate_sha256) == CandidateStatus.ARCHIVED and status == CandidateStatus.CHAMPION:
            raise ValueError("ARCHIVED candidates can never be automatically promoted to CHAMPION")

        prev_hash = self._entries[-1].entry_sha256 if self._entries else "0" * 64
        seq = len(self._entries) + 1
        ts = utc_now_iso()
        body = {
            "seq": seq,
            "prev_entry_sha256": prev_hash,
            "ts_utc": ts,
            "candidate_sha256": candidate_sha256,
            "parent_sha256": parent_sha256,
            "benchmark_version": benchmark_version,
            "behavioral_niche": behavioral_niche,
            "status": status.value,
            "metrics": metrics.model_dump(mode="json"),
            "verdict_decision": verdict_decision,
            "reasons": list(reasons),
        }
        entry = ArchiveEntry(
            seq=seq,
            prev_entry_sha256=prev_hash,
            entry_sha256=context_digest(body),
            ts_utc=ts,
            candidate_sha256=candidate_sha256,
            parent_sha256=parent_sha256,
            benchmark_version=benchmark_version,
            behavioral_niche=behavioral_niche,
            status=status,
            metrics=metrics,
            verdict_decision=verdict_decision,
            reasons=reasons,
        )
        self._entries.append(entry)
        self._latest_status[candidate_sha256] = status
        if status == CandidateStatus.CHAMPION:
            self._champion_sha = candidate_sha256
            self._champion_metrics = metrics
        return entry

    def verify_chain(self) -> bool:
        expected_prev = "0" * 64
        for idx, entry in enumerate(self._entries, start=1):
            if entry.seq != idx or entry.prev_entry_sha256 != expected_prev:
                return False
            body = {
                "seq": entry.seq,
                "prev_entry_sha256": entry.prev_entry_sha256,
                "ts_utc": entry.ts_utc,
                "candidate_sha256": entry.candidate_sha256,
                "parent_sha256": entry.parent_sha256,
                "benchmark_version": entry.benchmark_version,
                "behavioral_niche": entry.behavioral_niche,
                "status": entry.status.value,
                "metrics": entry.metrics.model_dump(mode="json"),
                "verdict_decision": entry.verdict_decision,
                "reasons": list(entry.reasons),
            }
            if context_digest(body) != entry.entry_sha256:
                return False
            expected_prev = entry.entry_sha256
        return True

    def diverse_elites(self) -> dict[str, ArchiveEntry]:
        """Best entry per behavioral niche (MAP-Elites style diversity tracking)."""
        elites: dict[str, ArchiveEntry] = {}
        for entry in self._entries:
            cur = elites.get(entry.behavioral_niche)
            if cur is None or entry.metrics.j1_correctness > cur.metrics.j1_correctness:
                elites[entry.behavioral_niche] = entry
        return elites


class EvolutionEngine:
    """Offline experimentation engine: generates critiques/patches, archives, and requests promotion."""

    def __init__(
        self,
        assurance: AssuranceEngine,
        archive: Optional[DarwinArchive] = None,
        policy: Optional[ControlPolicy] = None,
        evolution_authority_id: str = "evolution_engine_v31",
        evaluator_authority_id: str = "independent_assurance_v31",
    ) -> None:
        self.assurance = assurance
        self.archive = archive or DarwinArchive()
        self.policy = policy or load_control_policy()
        self.evolution_authority_id = evolution_authority_id
        self.evaluator_authority_id = evaluator_authority_id

    def is_protected_artifact(self, artifact_path: str) -> bool:
        norm = artifact_path.replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        norm = norm.lstrip("/")
        if norm in PROTECTED_ASSETS:
            return True
        return any(norm.startswith(prefix) for prefix in self.policy.protected_prefixes)

    def seed_champion(
        self,
        *,
        champion_sha256: str,
        benchmark_version: str,
        metrics: BenchmarkMetrics,
        behavioral_niche: str = "baseline",
    ) -> ArchiveEntry:
        return self.archive.append(
            candidate_sha256=champion_sha256,
            parent_sha256="0" * 64,
            benchmark_version=benchmark_version,
            behavioral_niche=behavioral_niche,
            status=CandidateStatus.CHAMPION,
            metrics=metrics,
            verdict_decision="SEED_CHAMPION",
        )

    def propose_candidate(
        self,
        *,
        critique: FailureCritique,
        benchmark_version: str,
        allow_protected_proposal: bool = False,
    ) -> EvolutionCandidate:
        protected = self.is_protected_artifact(critique.target_artifact)
        if protected and not allow_protected_proposal:
            raise ProtectedAssetMutationError(
                f"direct mutation of protected asset forbidden: {critique.target_artifact}"
            )
        parent_sha = self.archive.champion_sha256 or "0" * 64
        cand_sha = context_digest(
            {
                "parent_sha256": parent_sha,
                "benchmark_version": benchmark_version,
                "target_artifact": critique.target_artifact,
                "proposed_diff": critique.proposed_diff,
            }
        )
        return EvolutionCandidate(
            candidate_sha256=cand_sha,
            parent_sha256=parent_sha,
            benchmark_version=benchmark_version,
            target_artifact=critique.target_artifact,
            proposed_diff=critique.proposed_diff,
            behavioral_niche=critique.behavioral_niche,
            touches_protected_artifact=protected,
            critique=critique,
        )

    def evaluate_and_archive(
        self,
        *,
        candidate: EvolutionCandidate,
        candidate_metrics: BenchmarkMetrics,
        claim_type: Literal["quality_improvement", "efficiency_only", "quality_cost_tradeoff"] = "quality_improvement",
        human_approved: bool = False,
        tradeoff_rule_approved: bool = False,
    ) -> EvolutionOutcome:
        if self.archive.champion_sha256 is None or self.archive.champion_metrics is None:
            raise RuntimeError("archive must have a seeded CHAMPION before evaluating candidates")

        verdict = self.assurance.evaluate_promotion(
            PromotionRequest(
                candidate_sha256=candidate.candidate_sha256,
                champion_sha256=self.archive.champion_sha256,
                planner_authority_id=self.evolution_authority_id,
                evaluator_authority_id=self.evaluator_authority_id,
                candidate=candidate_metrics,
                champion=self.archive.champion_metrics,
                claim_type=claim_type,
                touches_protected_artifact=candidate.touches_protected_artifact,
                human_approved=human_approved,
                tradeoff_rule_approved=tradeoff_rule_approved,
            )
        )

        if verdict.decision == "PROMOTE":
            status = CandidateStatus.CHAMPION
        elif verdict.decision == "PENDING_HUMAN_APPROVAL":
            status = CandidateStatus.CANDIDATE
        else:
            status = CandidateStatus.ARCHIVED

        entry = self.archive.append(
            candidate_sha256=candidate.candidate_sha256,
            parent_sha256=candidate.parent_sha256,
            benchmark_version=candidate.benchmark_version,
            behavioral_niche=candidate.behavioral_niche,
            status=status,
            metrics=candidate_metrics,
            verdict_decision=verdict.decision,
            reasons=verdict.reasons,
        )
        return EvolutionOutcome(
            candidate=candidate,
            verdict=verdict,
            final_status=status,
            archive_entry=entry,
        )
