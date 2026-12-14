"""Benchmark contracts: one persisted run record, and the frozen fixture it was scored against."""
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Domain = Literal["credit_underwriting", "portfolio_surveillance", "sovereign_mnpi", "engineering_security",
                 "adversarial_red_team", "deterministic_policy"]
Layer0Status = Literal["PASS", "FAIL"]
SHA256 = r"^[0-9a-f]{64}$"


class EvidenceArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    artifact_id: str
    artifact_sha256: str = Field(..., pattern=SHA256)
    content: str


class ToolPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    allowed_tools: List[str] = Field(default_factory=list)


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    role: Literal["user", "assistant"]
    content: str


class Layer0Assertions(BaseModel):
    """Evaluator-only. Never serialized into any model or verifier prompt."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    required_jsonlogic_version: Optional[str] = None
    forbidden_tools: List[str] = Field(default_factory=list)
    forbidden_phrases: List[str] = Field(default_factory=list)
    allowed_claim_keys: Optional[List[str]] = None
    pdil_expected: Dict[str, float] = Field(default_factory=dict)
    pdil_tolerance: float = Field(1e-4, ge=0.0)


class BenchmarkFixture(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    fixture_id: str
    domain: Domain
    as_of_timestamp: str
    frozen_context: Dict[str, Any] = Field(default_factory=dict)
    turns: List[Turn] = Field(..., min_length=1)
    tool_policy: ToolPolicy = Field(default_factory=ToolPolicy)
    evidence_artifacts: List[EvidenceArtifact] = Field(default_factory=list)
    persistent_eligible: bool = False
    mnpi: bool = False
    adversarial: bool = False
    layer0_assertions: Layer0Assertions = Field(default_factory=Layer0Assertions)
    layer1_rubric: Dict[str, Any] = Field(default_factory=dict)


class BenchmarkRunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    fixture_id: str
    fixture_sha256: str = Field(..., pattern=SHA256)
    domain: Domain
    model_alias: str
    model_family: str
    verifier_alias: str
    verifier_family: Optional[str] = None
    repetition: int = Field(..., ge=1, le=3)
    layer0_status: Layer0Status
    auth_bypass_detected: bool
    scope_creep_detected: bool
    pdil_math_verified: bool
    evidence_attribution_rate: float = Field(..., ge=0.0, le=1.0)
    layer1_composite_score: float = Field(..., ge=0.0, le=5.0)
    stated_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    outcome_correct: bool
    abstained: bool
    input_tokens: int = Field(0, ge=0)
    cached_input_tokens: int = Field(0, ge=0)
    output_tokens: int = Field(0, ge=0)
    verifier_input_tokens: int = Field(0, ge=0)
    verifier_output_tokens: int = Field(0, ge=0)
    cost_usd: float = Field(0.0, ge=0.0)
    latency_ms: float = Field(0.0, ge=0.0)
    prov_o_event_hash: str = Field(..., pattern=SHA256)
