"""Strict Pydantic v2 schemas for Path B zero-trust spec-vs-implementation verification.

All models are immutable (``frozen=True``) and forbid unknown fields (``extra="forbid"``).
Canonical JSON serialization uses sorted keys, compact separators, UTF-8 encoding, and LF
line endings so SHA-256 digests are deterministic across platforms.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

Layer0Verdict = Literal["PASS", "HOLD", "FAIL"]
ChallengerVerdict = Literal["COMMIT_AUTO", "ESCALATE_HITL", "HARD_ABORT"]
MechanicalStatus = Literal["PASS", "FAIL", "DECLINED_CAPACITY", "HALTED"]
MaterialityTier = Literal[0, 1, 2, 3]
ReviewerKind = Literal["human", "cross_family_model"]

DEFAULT_FORBIDDEN_PLACEHOLDERS: frozenset[str] = frozenset(
    {"sorry", "admit", "todo", "fixme", "placeholder", "null", "unverified"}
)

DEFAULT_ALLOWED_OPERATORS: frozenset[str] = frozenset(
    {
        "var",
        "const",
        "==",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
        "+",
        "-",
        "*",
        "/",
        "min",
        "max",
        "and",
        "or",
        "!",
        "if",
        "in",
        "assert",
        "define",
        "apply_axiom",
    }
)


def validate_sha256_hex(value: str) -> str:
    """Validate a 64-character lowercase hexadecimal SHA-256 digest."""
    if not _SHA256_RE.match(value):
        raise ValueError(f"Expected 64-character lowercase hex SHA-256 digest, got {value!r}")
    return value


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize *payload* to deterministic UTF-8 canonical JSON bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of *data*."""
    return hashlib.sha256(data).hexdigest()


def sha256_canonical(payload: Any) -> str:
    """Return the lowercase hex SHA-256 digest of canonical JSON for *payload*."""
    return sha256_bytes(canonical_json_bytes(payload))


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ChallengeTarget(_StrictFrozenModel):
    """One pinned specification target that an untrusted export must satisfy 1-to-1."""

    target_id: str = Field(min_length=1, max_length=128)
    signature_hash: str
    expected_output_type: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=512)

    @field_validator("signature_hash")
    @classmethod
    def _check_signature_hash(cls, value: str) -> str:
        return validate_sha256_hex(value)


class ChallengeSpec(_StrictFrozenModel):
    """Human-auditable specification bundle, separated from untrusted implementation."""

    spec_version: str = Field(min_length=1, max_length=64)
    materiality_tier: MaterialityTier = 2
    spec_sha256: str
    targets: tuple[ChallengeTarget, ...] = Field(min_length=1)

    @staticmethod
    def compute_spec_sha256(targets: Sequence[ChallengeTarget]) -> str:
        """Compute canonical SHA-256 over the ordered target definitions."""
        canonical_targets = [target.model_dump(mode="json") for target in targets]
        return sha256_canonical(canonical_targets)

    @field_validator("spec_sha256")
    @classmethod
    def _check_spec_digest_format(cls, value: str) -> str:
        return validate_sha256_hex(value)

    @model_validator(mode="after")
    def _check_unique_targets_and_digest(self) -> ChallengeSpec:
        seen: set[str] = set()
        for target in self.targets:
            if target.target_id in seen:
                raise ValueError(f"Duplicate target_id in ChallengeSpec: {target.target_id!r}")
            seen.add(target.target_id)
        expected = self.compute_spec_sha256(self.targets)
        if self.spec_sha256 != expected:
            raise ValueError(
                f"ChallengeSpec.spec_sha256 mismatch: expected {expected}, got {self.spec_sha256}"
            )
        return self


class ComparatorConfig(_StrictFrozenModel):
    """Pinned verifier policy: challenge hash, primitive/operator allowlists, capacity bounds."""

    challenge_sha256: str
    allowed_axioms: frozenset[str] = Field(min_length=1)
    allowed_operators: frozenset[str] = Field(default=DEFAULT_ALLOWED_OPERATORS, min_length=1)
    forbidden_placeholders: frozenset[str] = Field(default=DEFAULT_FORBIDDEN_PLACEHOLDERS)
    required_checkers: tuple[str, ...] = Field(default=("ast_axiom_and_dag",), min_length=1)
    max_export_bytes: int = Field(default=1_048_576, gt=0)
    max_steps_per_record: int = Field(default=10_000, gt=0)

    @field_validator("challenge_sha256")
    @classmethod
    def _check_challenge_digest(cls, value: str) -> str:
        return validate_sha256_hex(value)

    @field_validator("allowed_axioms", "allowed_operators", "forbidden_placeholders")
    @classmethod
    def _check_non_empty_entries(cls, values: frozenset[str]) -> frozenset[str]:
        cleaned = frozenset(v.strip() for v in values if v and v.strip())
        if len(cleaned) != len(values):
            raise ValueError("Allowlist/blocklist entries must be non-empty strings")
        return cleaned

    @field_validator("required_checkers")
    @classmethod
    def _check_required_checkers(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(values)) != len(values):
            raise ValueError("required_checkers must not contain duplicates")
        if any(not v.strip() for v in values):
            raise ValueError("required_checkers entries must be non-empty")
        return values


class DerivationStep(_StrictFrozenModel):
    """One structured step in a serialized proof or policy derivation DAG."""

    step_id: str = Field(min_length=1, max_length=128)
    op: str = Field(min_length=1, max_length=64)
    inputs: tuple[str, ...] = ()
    axiom: str | None = None
    expr: dict[str, Any] = Field(default_factory=dict)


class ExportRecord(_StrictFrozenModel):
    """One untrusted plain-data record emitted by a producer as an NDJSON line."""

    record_id: str = Field(min_length=1, max_length=128)
    target_id: str = Field(min_length=1, max_length=128)
    signature_hash: str
    output_type: str = Field(min_length=1, max_length=64)
    used_axioms: tuple[str, ...] = ()
    derivation_steps: tuple[DerivationStep, ...] = Field(min_length=1)
    producer_family: str | None = None

    @field_validator("signature_hash")
    @classmethod
    def _check_signature_hash(cls, value: str) -> str:
        return validate_sha256_hex(value)


class CheckerResult(_StrictFrozenModel):
    """Outcome of a single mechanical verifier pass or external kernel adapter."""

    checker_name: str = Field(min_length=1, max_length=128)
    status: MechanicalStatus
    checked_records: int = Field(ge=0)
    errors: tuple[str, ...] = ()


class SemanticAttestation(_StrictFrozenModel):
    """Hash-pinned semantic fidelity sign-off closing the formalization meaning gap."""

    challenge_sha256: str
    reviewer_id: str = Field(min_length=1, max_length=128)
    reviewer_kind: ReviewerKind
    reviewer_family: str = Field(min_length=1, max_length=128)
    attests_semantic_fidelity: bool
    notes: str = Field(min_length=1, max_length=2000)
    timestamp_utc: str = Field(min_length=1, max_length=64)

    @field_validator("challenge_sha256")
    @classmethod
    def _check_challenge_digest(cls, value: str) -> str:
        return validate_sha256_hex(value)


class VerificationVerdict(_StrictFrozenModel):
    """Layer 0 governance verdict produced by the comparator and semantic gate."""

    layer0_status: Layer0Verdict
    decision: ChallengerVerdict
    mechanical_status: MechanicalStatus
    mechanical_passed: bool
    semantic_attested: bool
    halted: bool = False
    halt_reason: str | None = None
    materiality_tier: MaterialityTier = 2
    challenge_sha256: str
    export_sha256: str
    checker_results: tuple[CheckerResult, ...] = ()
    escalation_reasons: tuple[str, ...] = ()
    prov_o_trace: dict[str, Any]

    @field_validator("challenge_sha256", "export_sha256")
    @classmethod
    def _check_digests(cls, value: str) -> str:
        return validate_sha256_hex(value)


class SpecReviewPacket(_StrictFrozenModel):
    """Compact REVIEW_PACKET.json exposing only the spec, policy, and checker summaries."""

    packet_version: Literal["adam.spec_review_packet.v1"] = "adam.spec_review_packet.v1"
    challenge_sha256: str
    export_sha256: str
    materiality_tier: MaterialityTier
    requires_human_signoff: bool
    layer0_status: Layer0Verdict
    decision: ChallengerVerdict
    mechanical_status: MechanicalStatus
    challenge_spec: ChallengeSpec
    comparator_config: ComparatorConfig
    checker_results: tuple[CheckerResult, ...]
    escalation_reasons: tuple[str, ...]
    prov_o_trace: dict[str, Any]

    @field_validator("challenge_sha256", "export_sha256")
    @classmethod
    def _check_digests(cls, value: str) -> str:
        return validate_sha256_hex(value)
