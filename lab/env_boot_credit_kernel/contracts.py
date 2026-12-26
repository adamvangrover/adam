"""Frozen Pydantic v2 contracts for ADAM v30.1.1 Phase 1 Path B boot & RPC."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

EgressMode = Literal["standard_api", "vpc_zero_egress", "offline_replay"]
RPCMethod = Literal[
    "simulate_credit_risk",
    "covenant_headroom_calculator",
    "arbitration_calculator",
    "log_state_transition",
]
MaterialityTier = Literal[0, 1, 2, 3]
Layer0Verdict = Literal["PASS", "HOLD", "FAIL"]
ChallengerVerdict = Literal["COMMIT_AUTO", "ESCALATE_HITL", "HARD_ABORT"]


def _validate_sha256_hex(value: str) -> str:
    if not _SHA256_RE.match(value):
        raise ValueError(f"Expected 64-character lowercase hex SHA-256 digest, got {value!r}")
    return value


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BootManifest(_StrictFrozenModel):
    """Immutable manifest emitted at Stage 5 of the fail-closed boot sequence."""

    run_id: str = Field(min_length=1, max_length=128)
    booted_at_utc: str = Field(min_length=1)
    git_commit_sha: str = Field(min_length=7, max_length=64)
    uv_lock_sha256: str
    fixture_manifest_sha256: str
    jsonlogic_version: str = Field(min_length=1)
    halt_latch_clear: Literal[True]
    allowed_root: str = Field(min_length=1)
    egress_mode: EgressMode
    boot_sha256: str

    @field_validator("uv_lock_sha256", "fixture_manifest_sha256", "boot_sha256")
    @classmethod
    def _check_digest(cls, value: str) -> str:
        return _validate_sha256_hex(value)


class CreditKernelRPCRequest(_StrictFrozenModel):
    """Strict JSON-RPC 2.0 request envelope for deterministic credit-kernel calls."""

    jsonrpc: Literal["2.0"]
    request_id: str = Field(min_length=1, max_length=128)
    boot_sha256: str
    method: RPCMethod
    jsonlogic_version: str = Field(min_length=1)
    params: dict[str, Any]

    @field_validator("boot_sha256")
    @classmethod
    def _check_boot_digest(cls, value: str) -> str:
        return _validate_sha256_hex(value)


class CreditKernelRPCResponse(_StrictFrozenModel):
    """Strict JSON-RPC 2.0 response envelope with PDIL reproducibility fields."""

    jsonrpc: Literal["2.0"]
    request_id: str = Field(min_length=1, max_length=128)
    result: dict[str, Any]
    formula: str = Field(min_length=1)
    input_refs: list[str]
    units: str = Field(min_length=1)
    rounding: str = Field(min_length=1)
    jsonlogic_version: str = Field(min_length=1)
    prov_o_event_id: str = Field(min_length=1)


class ReviewPacket(_StrictFrozenModel):
    """Immutable Layer 0/1/3 review packet for Path B promotion gates."""

    boot_sha256: str
    git_commit_sha: str = Field(min_length=7, max_length=64)
    materiality_tier: MaterialityTier
    layer0_verdict: Layer0Verdict
    layer1_composite_score: float = Field(ge=0.0, le=5.0)
    paired_eval_summary: dict[str, Any]
    adversarial_challenger_verdict: ChallengerVerdict
    prov_o_ledger_uri: str = Field(min_length=1)
    artifact_sha256_list: list[str]

    @field_validator("boot_sha256")
    @classmethod
    def _check_boot_digest(cls, value: str) -> str:
        return _validate_sha256_hex(value)

    @field_validator("artifact_sha256_list")
    @classmethod
    def _check_artifact_digests(cls, values: list[str]) -> list[str]:
        return [_validate_sha256_hex(v) for v in values]
