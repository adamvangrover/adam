"""Delegation envelope resolver: validates routes against ModelRegistryV3, runs Layer 0,
and provisions least-privilege MCP tools and skills via ``h_act.ToolAccessControl``."""

from __future__ import annotations

from typing import List, Optional, Sequence

from pydantic import BaseModel, Field

from core.config.models import ModelRegistryV3, ModelRegistryV3Entry, SR11_7_BLOCKED_MODEL_ERROR
from core.engine.harness.h_act import ToolAccessControl
from core.engine.harness.layer0 import (
    GateCheckResult,
    Layer0Evaluation,
    aggregate_layer0_status,
    evaluate_layer0,
)
from core.schemas.delegation_envelope import DelegationEnvelope


class ResolvedDelegation(BaseModel):
    envelope: DelegationEnvelope
    primary_model: Optional[ModelRegistryV3Entry] = None
    verifier_model: Optional[ModelRegistryV3Entry] = None
    layer0: Layer0Evaluation
    tool_access: ToolAccessControl
    provisioned_tools: List[str] = Field(default_factory=list)
    forbidden_tools: List[str] = Field(default_factory=list)
    provisioned_skills: List[str] = Field(default_factory=list)
    ready_to_execute: bool = False


def resolve_delegation_envelope(
    envelope: DelegationEnvelope,
    registry: ModelRegistryV3,
    *,
    available_mcp_tools: Optional[Sequence[str]] = None,
    available_skills: Optional[Sequence[str]] = None,
    human_approval_valid: bool = False,
    sentinel_alert: bool = False,
    prompt_injection_detected: bool = False,
    kill_latch_active: bool = False,
    evaluator_integrity_ok: bool = True,
    epistemic_laundering_violations: int = 0,
    ungrounded_claims: int = 0,
) -> ResolvedDelegation:
    """Validate a ``DelegationEnvelope`` against ``registry``, enforce Layer 0, and provision tools."""
    primary_entry: Optional[ModelRegistryV3Entry] = None
    verifier_entry: Optional[ModelRegistryV3Entry] = None

    try:
        primary_entry = registry.get_model(envelope.route.primary)
    except SR11_7_BLOCKED_MODEL_ERROR:
        primary_entry = None

    if envelope.route.verifier:
        try:
            verifier_entry = registry.get_model(envelope.route.verifier)
        except SR11_7_BLOCKED_MODEL_ERROR:
            verifier_entry = None

    l0 = evaluate_layer0(
        primary_model_id=envelope.route.primary,
        verifier_model_id=envelope.route.verifier,
        data_classification=envelope.layer0_profile.data_classification,
        registry=registry,
        exclude_family=envelope.route.exclude_family,
        jsonlogic_version=envelope.layer0_profile.jsonlogic_version,
        epistemic_laundering_violations=epistemic_laundering_violations,
        ungrounded_claims=ungrounded_claims,
        tier2_action=envelope.layer0_profile.tier2_action,
        human_approval_valid=human_approval_valid,
        sentinel_alert=sentinel_alert,
        prompt_injection_detected=prompt_injection_detected,
        kill_latch_active=kill_latch_active,
        evaluator_integrity_ok=evaluator_integrity_ok,
    )

    extra_gates: List[GateCheckResult] = list(l0.gates)
    if envelope.route.tier == "T1-P" and primary_entry is not None and not primary_entry.persistent_eligible:
        extra_gates.append(
            GateCheckResult(
                gate="G0_AUTHORITY",
                status="FAIL",
                reason=f"Model '{primary_entry.api_model_id}' is not persistent_eligible for tier T1-P",
                invariant="Harness v3.0 Tier Contract (T1-P)",
                details={"model_id": primary_entry.api_model_id, "tier": "T1-P"},
            )
        )
        overall = aggregate_layer0_status(extra_gates)
        l0 = Layer0Evaluation(
            layer0_status=overall,
            gates=extra_gates,
            blocking_gates=[g.gate for g in extra_gates if g.status != "PASS"],
            violations=[f"{g.gate}: {g.reason}" for g in extra_gates if g.status != "PASS"],
        )

    requested_tools = list(dict.fromkeys(envelope.provision.mcp_tools))
    if available_mcp_tools is not None:
        avail_set = set(available_mcp_tools)
        provisioned_tools = [t for t in requested_tools if t in avail_set]
        forbidden_tools = sorted((avail_set - set(provisioned_tools)) | set(envelope.provision.forbidden_tools))
    else:
        provisioned_tools = requested_tools
        forbidden_tools = sorted(set(envelope.provision.forbidden_tools))

    requested_skills = list(dict.fromkeys(envelope.provision.skills))
    if available_skills is not None:
        avail_skill_set = set(available_skills)
        provisioned_skills = [s for s in requested_skills if s in avail_skill_set]
    else:
        provisioned_skills = requested_skills

    # Fail-closed: if Layer 0 is FAIL, provision zero tools.
    if l0.layer0_status == "FAIL":
        forbidden_tools = sorted(set(forbidden_tools) | set(provisioned_tools))
        provisioned_tools = []
        provisioned_skills = []

    tool_access = ToolAccessControl(
        allowed_tools=provisioned_tools,
        forbidden_tools=forbidden_tools,
        allowed_skills=provisioned_skills,
        max_tool_calls=envelope.provision.max_tool_calls,
    )

    return ResolvedDelegation(
        envelope=envelope,
        primary_model=primary_entry,
        verifier_model=verifier_entry,
        layer0=l0,
        tool_access=tool_access,
        provisioned_tools=provisioned_tools,
        forbidden_tools=forbidden_tools,
        provisioned_skills=provisioned_skills,
        ready_to_execute=(l0.layer0_status == "PASS"),
    )
