"""Pydantic contract for the ADAM Harness v3.0 Delegation Envelope."""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Optional

import yaml
from pydantic import BaseModel, Field

from core.config.models import ModelFamily, TierId

DataClassification = Literal["public", "internal", "confidential", "mnpi_vpc", "regulated_airgap"]
ImpactLevel = Literal["LOW", "MEDIUM", "HIGH"]
ProvisionEnv = Literal["local", "vpc", "airgap", "sandbox", "cloud_api"]
EpistemicClass = Literal[
    "OBSERVED",
    "CALCULATED",
    "SYNTHETIC_CALIBRATED",
    "STATIC_FIXTURE",
    "MODEL_EST",
    "PENDING",
    "REJECTED",
]


class Layer0Profile(BaseModel):
    data_classification: DataClassification = "internal"
    impact_level: ImpactLevel = "MEDIUM"
    tier2_action: bool = False
    epistemic_strict: bool = True
    jsonlogic_version: Optional[str] = "arbitration_decision_v30.1.2"


class DelegationRoute(BaseModel):
    tier: TierId
    primary: str = Field(..., min_length=1)
    verifier: Optional[str] = None
    exclude_family: Optional[ModelFamily] = None


class DelegationProvision(BaseModel):
    env: ProvisionEnv = "local"
    mcp_tools: List[str] = Field(default_factory=list)
    forbidden_tools: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    max_tool_calls: int = Field(default=16, ge=0)
    hitl_required: bool = False


class FrozenArtifact(BaseModel):
    uri: str = Field(..., min_length=1)
    sha256: str = Field(..., min_length=1)
    epistemic_class: EpistemicClass = "OBSERVED"


class ContextSlice(BaseModel):
    as_of: str = Field(..., min_length=1)
    frozen_artifacts: List[FrozenArtifact] = Field(default_factory=list)


class DelegationEnvelope(BaseModel):
    task_id: str = Field(..., min_length=1)
    workflow_id: Optional[str] = Field(default=None, pattern=r"^ADAM-[0-9]{2}$")
    objective: str = Field(..., min_length=1)
    layer0_profile: Layer0Profile
    route: DelegationRoute
    provision: DelegationProvision
    context_slice: ContextSlice
    acceptance_criteria: List[str] = Field(..., min_length=1)

    @classmethod
    def from_yaml(cls, path_or_text: str | Path) -> "DelegationEnvelope":
        if isinstance(path_or_text, Path):
            data = yaml.safe_load(path_or_text.read_text(encoding="utf-8"))
        else:
            is_file = False
            if "\n" not in path_or_text and "\r" not in path_or_text:
                try:
                    is_file = Path(path_or_text).is_file()
                except OSError:
                    is_file = False
            if is_file:
                data = yaml.safe_load(Path(path_or_text).read_text(encoding="utf-8"))
            else:
                data = yaml.safe_load(path_or_text)
        return cls.model_validate(data or {})
