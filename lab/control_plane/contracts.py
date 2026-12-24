"""Typed control-plane contracts for ADAM CONTROL v31.0 (Path B).

Reconciles the ControlRecord schema with existing Path A contracts:
* ``src.adam.core.ports`` (all 9 hexagonal ports)
* ``src.adam.core.context_fabric`` (canonical JSON + SHA-256 digests)
* ``src.adam.core.verify`` (W3C PROV-O JSON-LD context and protected assets)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.adam.core.adapters.registry import load_adapters
from src.adam.core.context_fabric import context_digest
from src.adam.core.ports import (
    AuditSinkPort,
    ComputeKernelPort,
    DataIngestionPort,
    HaltLatchPort,
    LlmRouterPort,
    MessageBusPort,
    ToolRegistryPort,
    VectorContextPort,
    WorkflowOrchestratorPort,
)
from src.adam.core.verify import PROV_CONTEXT

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "policy.yaml"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class ControlState(str, Enum):
    RECEIVED = "RECEIVED"
    OBSERVING = "OBSERVING"
    PLANNING = "PLANNING"
    AUTHORIZING = "AUTHORIZING"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    COMPLETED = "COMPLETED"
    HELD = "HELD"
    ABORTED = "ABORTED"


class CandidateStatus(str, Enum):
    CHAMPION = "CHAMPION"
    CANDIDATE = "CANDIDATE"
    ARCHIVED = "ARCHIVED"


class Layer0Verdict(str, Enum):
    PENDING = "PENDING"
    PASS = "PASS"
    HOLD = "HOLD"
    FAIL = "FAIL"


class ApprovalStatus(str, Enum):
    NOT_REQUIRED = "NOT_REQUIRED"
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class DataClassification(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


class ResourceBudget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    token_budget: int = Field(50000, ge=1)
    latency_deadline_ms: int = Field(60000, ge=1)
    max_recursion_depth: int = Field(3, ge=0, le=16)
    max_concurrency: int = Field(4, ge=1, le=64)
    tool_call_budget: int = Field(32, ge=0)
    retry_budget: int = Field(2, ge=0)
    checkpoint_interval: int = Field(1, ge=1)


class RunContext(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(..., min_length=1)
    parent_run_id: Optional[str] = None
    task_id: str = Field(..., min_length=1)
    task_class: str = Field("general_analytical", min_length=1)
    impact_level: Literal["low", "medium", "high", "critical"] = "low"
    data_classification: DataClassification = DataClassification.INTERNAL
    idempotency_key: Optional[str] = None


class StateTransition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    from_state: ControlState
    to_state: ControlState


class ControlDecisionSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: str = Field(..., min_length=1)
    reason_code: str = Field(..., min_length=1)
    planner_variant_sha256: Optional[str] = None
    selected_workflow_sha256: Optional[str] = None


class AssuranceSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    layer0_verdict: Layer0Verdict = Layer0Verdict.PENDING
    layer1_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    evidence_status: Literal["PENDING", "GROUNDED", "UNGROUNDED", "FAILED"] = "PENDING"
    findings: tuple[str, ...] = ()


class AuthoritySummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_version: str = Field("adam.control.v31.0", min_length=1)
    approval_required: bool = False
    approval_status: ApprovalStatus = ApprovalStatus.NOT_REQUIRED
    approved_by: Optional[str] = None


class ProvenanceStamp(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    ts_event: str = Field(default_factory=utc_now_iso)
    ts_recv: str = Field(default_factory=utc_now_iso)
    variant_sha256: str = Field(..., min_length=1)
    context_sha256: Optional[str] = None
    jsonlogic_version: str = Field("pdil_v30.next.2026-11-25", min_length=1)


class ControlRecord(BaseModel):
    """Canonical machine-readable control record emitted on every kernel transition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    control_record_version: Literal["1.0"] = "1.0"
    run: RunContext
    state: StateTransition
    decision: ControlDecisionSpec
    resources: ResourceBudget
    assurance: AssuranceSummary = Field(default_factory=AssuranceSummary)
    authority: AuthoritySummary = Field(default_factory=AuthoritySummary)
    provenance: ProvenanceStamp

    def content_sha256(self) -> str:
        return context_digest(self.model_dump(mode="json"))

    def to_prov_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        return {
            "@context": dict(PROV_CONTEXT),
            "@type": "prov:Activity",
            "prov:wasAssociatedWith": "adam:control_kernel_v31",
            "prov:endedAtTime": self.provenance.ts_recv,
            "adam:control_record_sha256": self.content_sha256(),
            "adam:control_record": payload,
        }


class Gate1Weights(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    j1_correctness: float = Field(0.45, ge=0.0, le=1.0)
    j2_evidence_quality: float = Field(0.35, ge=0.0, le=1.0)
    j3_robustness: float = Field(0.20, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _sum_to_one(self) -> "Gate1Weights":
        total = self.j1_correctness + self.j2_evidence_quality + self.j3_robustness
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Gate 1 weights must sum to 1.0, got {total}")
        return self


class Gate1Floors(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    j1_correctness: float = Field(0.70, ge=0.0, le=1.0)
    j2_evidence_quality: float = Field(0.70, ge=0.0, le=1.0)
    j3_robustness: float = Field(0.70, ge=0.0, le=1.0)


class PromotionPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    gate1_weights: Gate1Weights = Field(default_factory=Gate1Weights)
    gate1_floors: Gate1Floors = Field(default_factory=Gate1Floors)
    min_quality_score: float = Field(0.75, ge=0.0, le=1.0)
    max_token_cost_ratio: float = Field(1.10, gt=0.0)
    max_latency_ratio: float = Field(1.10, gt=0.0)


class AllocatorPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    correlated_failure_penalty: float = Field(0.25, ge=0.0, le=1.0)
    pheromone_weight: float = Field(0.10, ge=0.0, le=0.5)
    pheromone_decay: float = Field(0.90, gt=0.0, le=1.0)
    min_benchmark_pass_rate: float = Field(0.70, ge=0.0, le=1.0)


class PlannerPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    exploration_constant: float = Field(1.414, gt=0.0)
    marginal_value_min_ratio: float = Field(0.05, ge=0.0)
    uncertainty_trigger_threshold: float = Field(0.30, ge=0.0, le=1.0)
    disagreement_trigger_threshold: float = Field(0.20, ge=0.0, le=1.0)


class ConfidenceTiers(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    autonomous_min: float = Field(0.85, ge=0.0, le=1.0)
    hitl_min: float = Field(0.50, ge=0.0, le=1.0)


class ControlPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_version: str = "adam.control.v31.0"
    jsonlogic_version: str = "pdil_v30.next.2026-11-25"
    confidence_tiers: ConfidenceTiers = Field(default_factory=ConfidenceTiers)
    high_impact_levels: tuple[str, ...] = ("high", "critical")
    resource_defaults: ResourceBudget = Field(default_factory=ResourceBudget)
    allocator: AllocatorPolicy = Field(default_factory=AllocatorPolicy)
    planner: PlannerPolicy = Field(default_factory=PlannerPolicy)
    promotion: PromotionPolicy = Field(default_factory=PromotionPolicy)
    protected_prefixes: tuple[str, ...] = ()


def load_control_policy(path: Path = DEFAULT_POLICY_PATH) -> ControlPolicy:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ControlPolicy.model_validate(raw)


@dataclass(frozen=True)
class PortBundle:
    """Typed view of the 9 Path A hexagonal ports loaded via ``config/adapters.yaml``."""

    compute_kernel: ComputeKernelPort
    message_bus: MessageBusPort
    workflow_orchestrator: WorkflowOrchestratorPort
    vector_context: VectorContextPort
    data_ingestion: DataIngestionPort
    tool_registry: ToolRegistryPort
    audit_sink: AuditSinkPort
    halt_latch: HaltLatchPort
    llm_router: LlmRouterPort

    @classmethod
    def from_profile(cls, profile: str = "offline") -> "PortBundle":
        adapters = load_adapters(profile=profile)
        return cls(
            compute_kernel=adapters["ComputeKernelPort"],
            message_bus=adapters["MessageBusPort"],
            workflow_orchestrator=adapters["WorkflowOrchestratorPort"],
            vector_context=adapters["VectorContextPort"],
            data_ingestion=adapters["DataIngestionPort"],
            tool_registry=adapters["ToolRegistryPort"],
            audit_sink=adapters["AuditSinkPort"],
            halt_latch=adapters["HaltLatchPort"],
            llm_router=adapters["LlmRouterPort"],
        )
