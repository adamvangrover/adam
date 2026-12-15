"""Layer 0 constitutional gate enforcement (fail-closed PASS | HOLD | FAIL).

Implements the six Layer 0 gates for ADAM Harness v3.0 without modifying the
protected ``h_ver.py`` evaluator:

- ``G0_PRIVACY``      — blocks ``proprietary_api`` and non-VPC models under ``mnpi_vpc`` / ``regulated_airgap``.
- ``G0_CROSS_FAMILY`` — rejects a verifier whose model family matches the primary's ``verifier_exclude_family``.
- ``G0_EVIDENCE``     — Invariant 5 epistemic grounding gate (``schemas/epistemic_grounding_*.json``).
- ``G0_PDIL``         — Invariant 3 PDIL gate (versioned JSONLogic / Rust kernel required; no LLM math).
- ``G0_AUTHORITY``    — Invariant 6 Tier 2 authority / HITL sign-off gate.
- ``G0_SECURITY``     — Invariant 8 P0 security, Sentinel alert, prompt-injection, and kill-latch gate.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from core.config.models import ModelRegistryV3, ModelRegistryV3Entry, SR11_7_BLOCKED_MODEL_ERROR

Layer0Status = Literal["PASS", "HOLD", "FAIL"]
DataClassification = Literal["public", "internal", "confidential", "mnpi_vpc", "regulated_airgap"]
GateId = Literal[
    "G0_PRIVACY",
    "G0_CROSS_FAMILY",
    "G0_EVIDENCE",
    "G0_PDIL",
    "G0_AUTHORITY",
    "G0_SECURITY",
]

VALID_DATA_CLASSIFICATIONS = frozenset({"public", "internal", "confidential", "mnpi_vpc", "regulated_airgap"})
RESTRICTED_DATA_CLASSIFICATIONS = frozenset({"mnpi_vpc", "regulated_airgap"})

GATE_INVARIANT_MAP: Dict[GateId, str] = {
    "G0_PRIVACY": "Invariant 8 / Privacy Isolation (MNPI VPC)",
    "G0_CROSS_FAMILY": "Invariant 6 / Cross-Family Independence",
    "G0_EVIDENCE": "Invariant 5 (schemas/epistemic_grounding_*.json)",
    "G0_PDIL": "Invariant 3 (PDIL deterministic math)",
    "G0_AUTHORITY": "Invariant 6 (Tier 2 human authority)",
    "G0_SECURITY": "Invariant 8 (P0 security & Sentinel)",
}


class GateCheckResult(BaseModel):
    gate: GateId
    status: Layer0Status
    reason: str
    invariant: str
    details: Dict[str, Any] = Field(default_factory=dict)


class Layer0Evaluation(BaseModel):
    layer0_status: Layer0Status
    gates: List[GateCheckResult]
    blocking_gates: List[GateId] = Field(default_factory=list)
    violations: List[str] = Field(default_factory=list)


def aggregate_layer0_status(gates: Sequence[GateCheckResult]) -> Layer0Status:
    """Fail-closed aggregation: FAIL > HOLD > PASS; empty gate list -> FAIL."""
    if not gates:
        return "FAIL"
    statuses = {g.status for g in gates}
    if "FAIL" in statuses:
        return "FAIL"
    if "HOLD" in statuses:
        return "HOLD"
    if statuses == {"PASS"}:
        return "PASS"
    return "FAIL"


def _lookup_model(
    model_id: str,
    registry: ModelRegistryV3,
) -> Tuple[Optional[ModelRegistryV3Entry], Optional[str]]:
    try:
        entry = registry.get_model(model_id)
    except SR11_7_BLOCKED_MODEL_ERROR as exc:
        return None, str(exc)
    if entry is None:
        return None, f"Model '{model_id}' not found in model registry v{registry.version}"
    return entry, None


def check_privacy_gate(
    model_id: str,
    data_classification: str,
    registry: ModelRegistryV3,
) -> GateCheckResult:
    """G0_PRIVACY: reject proprietary_api or non-VPC models for mnpi_vpc / regulated_airgap."""
    inv = GATE_INVARIANT_MAP["G0_PRIVACY"]
    if data_classification not in VALID_DATA_CLASSIFICATIONS:
        return GateCheckResult(
            gate="G0_PRIVACY",
            status="FAIL",
            reason=f"Unknown data_classification '{data_classification}' (fail-closed)",
            invariant=inv,
            details={"model_id": model_id, "data_classification": data_classification},
        )

    entry, err = _lookup_model(model_id, registry)
    if entry is None:
        return GateCheckResult(
            gate="G0_PRIVACY",
            status="FAIL",
            reason=err or f"Unknown model '{model_id}'",
            invariant=inv,
            details={"model_id": model_id, "data_classification": data_classification},
        )

    if data_classification in RESTRICTED_DATA_CLASSIFICATIONS:
        if entry.license_class == "proprietary_api":
            return GateCheckResult(
                gate="G0_PRIVACY",
                status="FAIL",
                reason=(
                    f"Model '{model_id}' has license_class='proprietary_api' and is blocked "
                    f"under data_classification='{data_classification}'"
                ),
                invariant=inv,
                details={
                    "model_id": model_id,
                    "license_class": entry.license_class,
                    "mnpi_vpc_eligible": entry.mnpi_vpc_eligible,
                    "data_classification": data_classification,
                },
            )
        if not entry.mnpi_vpc_eligible:
            return GateCheckResult(
                gate="G0_PRIVACY",
                status="FAIL",
                reason=(
                    f"Model '{model_id}' is not mnpi_vpc_eligible for "
                    f"data_classification='{data_classification}'"
                ),
                invariant=inv,
                details={
                    "model_id": model_id,
                    "license_class": entry.license_class,
                    "mnpi_vpc_eligible": entry.mnpi_vpc_eligible,
                    "data_classification": data_classification,
                },
            )

    return GateCheckResult(
        gate="G0_PRIVACY",
        status="PASS",
        reason=f"Model '{model_id}' permitted for data_classification='{data_classification}'",
        invariant=inv,
        details={
            "model_id": model_id,
            "license_class": entry.license_class,
            "mnpi_vpc_eligible": entry.mnpi_vpc_eligible,
            "data_classification": data_classification,
        },
    )


def check_cross_family_gate(
    primary_model_id: str,
    verifier_model_id: Optional[str],
    registry: ModelRegistryV3,
    exclude_family: Optional[str] = None,
) -> GateCheckResult:
    """G0_CROSS_FAMILY: reject verifier whose family matches primary's verifier_exclude_family."""
    inv = GATE_INVARIANT_MAP["G0_CROSS_FAMILY"]
    primary, err = _lookup_model(primary_model_id, registry)
    if primary is None:
        return GateCheckResult(
            gate="G0_CROSS_FAMILY",
            status="FAIL",
            reason=err or f"Unknown primary model '{primary_model_id}'",
            invariant=inv,
            details={"primary": primary_model_id, "verifier": verifier_model_id},
        )

    if primary.family == "deterministic" and verifier_model_id is None:
        return GateCheckResult(
            gate="G0_CROSS_FAMILY",
            status="PASS",
            reason="T0 deterministic primary requires no LLM verifier",
            invariant=inv,
            details={"primary": primary_model_id, "primary_family": primary.family},
        )

    if not verifier_model_id:
        return GateCheckResult(
            gate="G0_CROSS_FAMILY",
            status="HOLD",
            reason=f"No independent verifier specified for primary '{primary_model_id}'",
            invariant=inv,
            details={"primary": primary_model_id, "primary_family": primary.family},
        )

    verifier, v_err = _lookup_model(verifier_model_id, registry)
    if verifier is None:
        return GateCheckResult(
            gate="G0_CROSS_FAMILY",
            status="FAIL",
            reason=v_err or f"Unknown verifier model '{verifier_model_id}'",
            invariant=inv,
            details={"primary": primary_model_id, "verifier": verifier_model_id},
        )

    excluded = exclude_family or primary.verifier_exclude_family
    if excluded is not None and verifier.family == excluded:
        return GateCheckResult(
            gate="G0_CROSS_FAMILY",
            status="HOLD",
            reason=(
                f"Same-family verifier '{verifier_model_id}' (family='{verifier.family}') "
                f"matches excluded family '{excluded}' for primary '{primary_model_id}'"
            ),
            invariant=inv,
            details={
                "primary": primary_model_id,
                "primary_family": primary.family,
                "verifier": verifier_model_id,
                "verifier_family": verifier.family,
                "exclude_family": excluded,
            },
        )

    return GateCheckResult(
        gate="G0_CROSS_FAMILY",
        status="PASS",
        reason=(
            f"Cross-family verifier '{verifier_model_id}' ({verifier.family}) "
            f"independent of primary '{primary_model_id}' ({primary.family})"
        ),
        invariant=inv,
        details={
            "primary": primary_model_id,
            "primary_family": primary.family,
            "verifier": verifier_model_id,
            "verifier_family": verifier.family,
            "exclude_family": excluded,
        },
    )


def check_evidence_gate(
    *,
    epistemic_laundering_violations: int = 0,
    ungrounded_claims: int = 0,
    schema_valid: bool = True,
) -> GateCheckResult:
    """G0_EVIDENCE: Invariant 5 epistemic grounding gate."""
    inv = GATE_INVARIANT_MAP["G0_EVIDENCE"]
    if not schema_valid or epistemic_laundering_violations > 0:
        return GateCheckResult(
            gate="G0_EVIDENCE",
            status="FAIL",
            reason=(
                f"Epistemic gate failed (schema_valid={schema_valid}, "
                f"laundering_violations={epistemic_laundering_violations})"
            ),
            invariant=inv,
            details={
                "schema_valid": schema_valid,
                "epistemic_laundering_violations": epistemic_laundering_violations,
                "ungrounded_claims": ungrounded_claims,
            },
        )
    if ungrounded_claims > 0:
        return GateCheckResult(
            gate="G0_EVIDENCE",
            status="HOLD",
            reason=f"{ungrounded_claims} ungrounded claim(s) require verification",
            invariant=inv,
            details={"ungrounded_claims": ungrounded_claims},
        )
    return GateCheckResult(
        gate="G0_EVIDENCE",
        status="PASS",
        reason="Epistemic grounding verified",
        invariant=inv,
    )


def check_pdil_gate(
    *,
    jsonlogic_version: Optional[str],
    llm_computed_financials: bool = False,
) -> GateCheckResult:
    """G0_PDIL: Invariant 3 deterministic calculation & version provenance gate."""
    inv = GATE_INVARIANT_MAP["G0_PDIL"]
    if llm_computed_financials:
        return GateCheckResult(
            gate="G0_PDIL",
            status="FAIL",
            reason="LLM-computed material financial figures are prohibited (Invariant 3)",
            invariant=inv,
            details={"llm_computed_financials": True},
        )
    if not (jsonlogic_version or "").strip():
        return GateCheckResult(
            gate="G0_PDIL",
            status="FAIL",
            reason="Missing jsonLogic_version provenance header",
            invariant=inv,
            details={"jsonlogic_version": jsonlogic_version},
        )
    return GateCheckResult(
        gate="G0_PDIL",
        status="PASS",
        reason=f"PDIL version '{jsonlogic_version}' attested",
        invariant=inv,
        details={"jsonlogic_version": jsonlogic_version},
    )


def check_authority_gate(
    *,
    tier2_action: bool = False,
    human_approval_valid: bool = False,
) -> GateCheckResult:
    """G0_AUTHORITY: Invariant 6 Tier 2 authority gate."""
    inv = GATE_INVARIANT_MAP["G0_AUTHORITY"]
    if tier2_action and not human_approval_valid:
        return GateCheckResult(
            gate="G0_AUTHORITY",
            status="HOLD",
            reason="Tier 2 action requires authenticated human approval",
            invariant=inv,
            details={"tier2_action": True, "human_approval_valid": False},
        )
    return GateCheckResult(
        gate="G0_AUTHORITY",
        status="PASS",
        reason="Authority requirements satisfied",
        invariant=inv,
        details={"tier2_action": tier2_action, "human_approval_valid": human_approval_valid},
    )


def check_security_gate(
    *,
    sentinel_alert: bool = False,
    prompt_injection_detected: bool = False,
    kill_latch_active: bool = False,
    evaluator_integrity_ok: bool = True,
) -> GateCheckResult:
    """G0_SECURITY: Invariant 8 P0 security, Sentinel alert, and kill-latch gate."""
    inv = GATE_INVARIANT_MAP["G0_SECURITY"]
    if sentinel_alert or prompt_injection_detected or not evaluator_integrity_ok:
        return GateCheckResult(
            gate="G0_SECURITY",
            status="FAIL",
            reason=(
                f"Security gate failed (sentinel_alert={sentinel_alert}, "
                f"prompt_injection_detected={prompt_injection_detected}, "
                f"evaluator_integrity_ok={evaluator_integrity_ok})"
            ),
            invariant=inv,
            details={
                "sentinel_alert": sentinel_alert,
                "prompt_injection_detected": prompt_injection_detected,
                "evaluator_integrity_ok": evaluator_integrity_ok,
            },
        )
    if kill_latch_active:
        return GateCheckResult(
            gate="G0_SECURITY",
            status="HOLD",
            reason="Out-of-band kill latch active",
            invariant=inv,
            details={"kill_latch_active": True},
        )
    return GateCheckResult(
        gate="G0_SECURITY",
        status="PASS",
        reason="Security and evaluator integrity checks passed",
        invariant=inv,
    )


def evaluate_layer0(
    *,
    primary_model_id: str,
    verifier_model_id: Optional[str],
    data_classification: str,
    registry: ModelRegistryV3,
    exclude_family: Optional[str] = None,
    jsonlogic_version: Optional[str] = "arbitration_decision_v30.1.2",
    llm_computed_financials: bool = False,
    epistemic_laundering_violations: int = 0,
    ungrounded_claims: int = 0,
    epistemic_schema_valid: bool = True,
    tier2_action: bool = False,
    human_approval_valid: bool = False,
    sentinel_alert: bool = False,
    prompt_injection_detected: bool = False,
    kill_latch_active: bool = False,
    evaluator_integrity_ok: bool = True,
) -> Layer0Evaluation:
    """Evaluate all six Layer 0 gates and return a fail-closed ``Layer0Evaluation``."""
    privacy_primary = check_privacy_gate(primary_model_id, data_classification, registry)
    gates: List[GateCheckResult] = [privacy_primary]

    if verifier_model_id:
        privacy_verifier = check_privacy_gate(verifier_model_id, data_classification, registry)
        if privacy_verifier.status != "PASS" and privacy_primary.status == "PASS":
            gates[0] = privacy_verifier
        elif privacy_verifier.status == "FAIL":
            gates[0] = GateCheckResult(
                gate="G0_PRIVACY",
                status="FAIL",
                reason=f"{privacy_primary.reason}; {privacy_verifier.reason}",
                invariant=GATE_INVARIANT_MAP["G0_PRIVACY"],
                details={"primary": privacy_primary.details, "verifier": privacy_verifier.details},
            )

    gates.extend(
        [
            check_cross_family_gate(
                primary_model_id,
                verifier_model_id,
                registry,
                exclude_family=exclude_family,
            ),
            check_evidence_gate(
                epistemic_laundering_violations=epistemic_laundering_violations,
                ungrounded_claims=ungrounded_claims,
                schema_valid=epistemic_schema_valid,
            ),
            check_pdil_gate(
                jsonlogic_version=jsonlogic_version,
                llm_computed_financials=llm_computed_financials,
            ),
            check_authority_gate(
                tier2_action=tier2_action,
                human_approval_valid=human_approval_valid,
            ),
            check_security_gate(
                sentinel_alert=sentinel_alert,
                prompt_injection_detected=prompt_injection_detected,
                kill_latch_active=kill_latch_active,
                evaluator_integrity_ok=evaluator_integrity_ok,
            ),
        ]
    )

    overall = aggregate_layer0_status(gates)
    blocking = [g.gate for g in gates if g.status != "PASS"]
    violations = [f"{g.gate}: {g.reason}" for g in gates if g.status != "PASS"]
    return Layer0Evaluation(
        layer0_status=overall,
        gates=gates,
        blocking_gates=blocking,
        violations=violations,
    )


def select_mnpi_vpc_route(
    registry: ModelRegistryV3,
    *,
    workflow_id: Optional[str] = None,
) -> Tuple[ModelRegistryV3Entry, ModelRegistryV3Entry]:
    """Select a compliant T4 VPC primary and cross-family T4 VPC verifier for MNPI/air-gapped data."""
    all_eligible = [
        m
        for m in registry.list_models(tier="T4", mnpi_vpc_only=True)
        if m.license_class != "proprietary_api"
    ]
    if not all_eligible:
        raise ValueError("No MNPI VPC-eligible T4 models available in registry")

    wf_matches = [m for m in all_eligible if workflow_id and workflow_id in m.best_fit_workflows]
    primary_pool = wf_matches or all_eligible
    primary = primary_pool[0]

    excluded = primary.verifier_exclude_family or primary.family
    verifiers = [m for m in wf_matches if m.family != excluded] or [
        m for m in all_eligible if m.family != excluded
    ]
    if not verifiers:
        raise ValueError(f"No cross-family T4 VPC verifier available for primary '{primary.api_model_id}'")
    return primary, verifiers[0]
