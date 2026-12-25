"""Module C.2 (Recursive): Darwin Gödel Machine (DGM) Stepping-Stone Phylogenetic Archive."""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
from collections.abc import Iterator
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from pydantic import BaseModel, ConfigDict, Field

from src.adam.core.ports import HaltLatchPort
from src.adam.lab.orchestration._governance import (
    GateVerdict,
    ProvOTraceEmitter,
    check_halt_latch,
    evaluate_promotion_gate,
)

DEFAULT_DARWIN_ARCHIVE_PATH = Path("state/darwin_archive.jsonl")


class DuplicateVariantError(ValueError):
    """Raised when attempting to append or promote a duplicate variant_id or sha256."""


class LineageIntegrityError(ValueError):
    """Raised when a variant references an unknown parent or archive lineage is corrupted."""


class ArchiveVariant(BaseModel):
    """Immutable entry stored in the append-only Darwin phylogenetic JSONL archive."""

    model_config = ConfigDict(strict=True, extra="forbid")

    variant_id: str = Field(..., min_length=1)
    parent_id: str | None = None
    sha256: str = Field(..., min_length=64, max_length=64)
    benchmark_score: float = Field(..., ge=0.0, le=1.0)
    token_cost: int = Field(..., ge=0)
    behavioral_descriptor: dict[str, float] = Field(default_factory=dict)
    layer0_pass: bool = True
    gate_verdict: GateVerdict = "HOLD"


class DarwinArchive:
    """Append-only JSONL phylogenetic archive with quality-diversity parent selection."""

    def __init__(
        self,
        archive_path: str | os.PathLike[str] = DEFAULT_DARWIN_ARCHIVE_PATH,
        *,
        halt_latch: HaltLatchPort | None = None,
        halt_file: str | os.PathLike[str] = ".adam_halt",
        trace_emitter: ProvOTraceEmitter | None = None,
    ) -> None:
        self.archive_path = Path(archive_path)
        self.halt_latch = halt_latch
        self.halt_file = halt_file
        self.trace_emitter = trace_emitter or ProvOTraceEmitter()
        self._variants: list[ArchiveVariant] = []
        self._by_id: dict[str, ArchiveVariant] = {}
        self._by_sha: dict[str, ArchiveVariant] = {}
        if self.archive_path.is_file():
            self._load()

    def _load(self) -> None:
        self._variants.clear()
        self._by_id.clear()
        self._by_sha.clear()
        if not self.archive_path.is_file():
            return
        for line_no, raw_line in enumerate(self.archive_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            variant = ArchiveVariant.model_validate(json.loads(stripped))
            if variant.variant_id in self._by_id or variant.sha256 in self._by_sha:
                raise DuplicateVariantError(f"Duplicate variant at line {line_no}: {variant.variant_id}")
            if variant.parent_id is not None and variant.parent_id not in self._by_id:
                raise LineageIntegrityError(
                    f"Broken lineage at line {line_no}: parent {variant.parent_id!r} not found"
                )
            self._variants.append(variant)
            self._by_id[variant.variant_id] = variant
            self._by_sha[variant.sha256] = variant

    @contextlib.contextmanager
    def _locked_archive(self) -> Iterator[None]:
        self.archive_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.archive_path.with_suffix(self.archive_path.suffix + ".lock")
        with lock_path.open("a+", encoding="utf-8") as lock_fh:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    @property
    def variants(self) -> list[ArchiveVariant]:
        return list(self._variants)

    def append_variant(
        self,
        *,
        variant_id: str,
        parent_id: str | None,
        sha256: str,
        benchmark_score: float,
        token_cost: int,
        behavioral_descriptor: dict[str, float],
        layer0_pass: bool = True,
        parent_run_id: str | None = None,
    ) -> ArchiveVariant:
        """Gate and append a new variant to the JSONL archive, rejecting duplicates or broken parents."""
        check_halt_latch(self.halt_latch, self.halt_file)

        with self._locked_archive():
            check_halt_latch(self.halt_latch, self.halt_file)
            self._load()
            if variant_id in self._by_id:
                raise DuplicateVariantError(f"Duplicate variant_id: {variant_id}")
            if sha256 in self._by_sha:
                raise DuplicateVariantError(f"Duplicate variant sha256: {sha256}")

            parent: ArchiveVariant | None = None
            if parent_id is not None:
                parent = self._by_id.get(parent_id)
                if parent is None:
                    raise LineageIntegrityError(f"Unknown parent_id: {parent_id}")

            gate = evaluate_promotion_gate(
                layer0_pass,
                benchmark_score,
                token_cost,
                baseline_score=parent.benchmark_score if parent is not None else None,
                baseline_tokens=parent.token_cost if parent is not None else None,
            )
            verdict: GateVerdict = gate.verdict if parent is not None else ("HOLD" if layer0_pass else "REJECT")

            variant = ArchiveVariant(
                variant_id=variant_id,
                parent_id=parent_id,
                sha256=sha256,
                benchmark_score=benchmark_score,
                token_cost=token_cost,
                behavioral_descriptor=dict(behavioral_descriptor),
                layer0_pass=layer0_pass,
                gate_verdict=verdict,
            )

            with self.archive_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(variant.model_dump(mode="json"), sort_keys=True) + "\n")

            self._variants.append(variant)
            self._by_id[variant.variant_id] = variant
            self._by_sha[variant.sha256] = variant

        self.trace_emitter.emit(
            activity="darwin_archive",
            variant_sha256=variant.sha256,
            token_cost=variant.token_cost,
            gate_verdict=variant.gate_verdict,
            parent_run_id=parent_run_id,
            metadata={"variant_id": variant.variant_id, "parent_id": variant.parent_id},
        )
        return variant

    def verify_lineage(self) -> bool:
        """Verify SHA-256 uniqueness, parent lineage order, and fail-closed promotion invariants."""
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()
        for variant in self._variants:
            if variant.variant_id in seen_ids or variant.sha256 in seen_hashes:
                return False
            if variant.parent_id is not None and variant.parent_id not in seen_ids:
                return False
            if variant.gate_verdict == "PROMOTE_CANDIDATE" and not variant.layer0_pass:
                return False
            seen_ids.add(variant.variant_id)
            seen_hashes.add(variant.sha256)
        return True

    def _behavioral_novelty(self, variant: ArchiveVariant, pool: list[ArchiveVariant]) -> float:
        keys = sorted({k for v in pool for k in v.behavioral_descriptor})
        if not keys:
            return 0.0
        centroid = {
            k: sum(v.behavioral_descriptor.get(k, 0.0) for v in pool) / float(len(pool))
            for k in keys
        }
        sq_dist = sum((variant.behavioral_descriptor.get(k, 0.0) - centroid[k]) ** 2 for k in keys)
        return math.sqrt(sq_dist)

    def select_parent(
        self,
        *,
        rng: random.Random | None = None,
        diversity_weight: float = 0.45,
    ) -> ArchiveVariant:
        """Quality-diversity parent sampling balancing benchmark quality and under-explored stepping stones."""
        check_halt_latch(self.halt_latch, self.halt_file)
        eligible = [v for v in self._variants if v.layer0_pass]
        if not eligible:
            raise ValueError("No Layer-0-passing variants available in DarwinArchive")

        children_counts: dict[str, int] = {v.variant_id: 0 for v in eligible}
        for v in self._variants:
            if v.parent_id in children_counts:
                children_counts[v.parent_id] += 1

        novelties = {v.variant_id: self._behavioral_novelty(v, eligible) for v in eligible}
        max_novelty = max(novelties.values()) or 1.0

        weights: list[float] = []
        for v in eligible:
            quality = v.benchmark_score
            under_explored = 1.0 / (1.0 + float(children_counts[v.variant_id]))
            novelty = novelties[v.variant_id] / max_novelty
            diversity = 0.6 * under_explored + 0.4 * novelty
            weight = max(1e-6, (1.0 - diversity_weight) * quality + diversity_weight * diversity)
            weights.append(weight)

        sampler = rng if rng is not None else random.Random()
        return sampler.choices(eligible, weights=weights, k=1)[0]
