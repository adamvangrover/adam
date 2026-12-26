"""Blind cross-family h_ver arbitrator backed by core.engine.harness.h_ver + rules.jsonLogic."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from core.engine.harness.h_ctrl import strip_unblinding_fields
from core.engine.harness.h_ver import (
    ArbitrationPolicyConfig,
    ArbitrationVerdict,
    CreditClaimSnapshot,
    PdilResult,
    arbitrate_pre_stop,
)
from lab.env_boot_credit_kernel import otel_keys
from lab.env_boot_credit_kernel.contracts import MaterialityTier
from lab.env_boot_credit_kernel.prov_logger import ProvLogger

ArbitrationDecision = Literal["HARD_ABORT", "REPAIR_TO_H_CTX", "ESCALATE_HITL", "COMMIT_AUTO"]


_EXTRA_UNBLINDING_KEYS = frozenset(
    {"reasoning_trace", "chain_of_thought", "cot", "thinking", "stated_confidence", "confidence"}
)


def strip_primary_unblinding(primary_output: dict[str, Any]) -> dict[str, Any]:
    """Strip CoT, reasoning traces, and stated confidence before blind verification."""
    cleaned = strip_unblinding_fields(primary_output)
    return {k: v for k, v in cleaned.items() if k not in _EXTRA_UNBLINDING_KEYS}


class ArbitrationOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: ArbitrationDecision
    layer0_status: Literal["PASS", "HOLD", "FAIL"]
    min_dag_confidence: float = Field(ge=0.0, le=1.0)
    materiality_tier: MaterialityTier
    repair_cycle: int = Field(ge=0)
    primary_family: str
    verifier_family: str
    jsonlogic_version: str
    escalation_reasons: list[str] = Field(default_factory=list)
    prov_o_event_id: Optional[str] = None
    core_verdict: dict[str, Any]


class HVerArbitrator:
    """Enforces cross-family blindness, confidence/materiality floors, and jsonLogic arbitration."""

    def __init__(
        self,
        *,
        policy: Optional[ArbitrationPolicyConfig] = None,
        prov_logger: Optional[ProvLogger] = None,
        boot_sha256: Optional[str] = None,
    ) -> None:
        self._policy = policy or ArbitrationPolicyConfig(max_repair_cycles=1)
        self._prov_logger = prov_logger
        self._boot_sha256 = boot_sha256

    def arbitrate(
        self,
        primary: CreditClaimSnapshot,
        verifier: CreditClaimSnapshot,
        pdil: PdilResult,
        *,
        materiality_tier: MaterialityTier = 1,
        repair_cycle: int = 0,
    ) -> ArbitrationOutcome:
        """Run blind cross-family arbitration with Layer 0, confidence, and materiality gates."""
        if primary.model_family.strip().lower() == verifier.model_family.strip().lower():
            raise ValueError(
                f"Cross-family violation: primary ({primary.model_family}) == verifier ({verifier.model_family})"
            )

        verdict: ArbitrationVerdict = arbitrate_pre_stop(
            primary,
            verifier,
            pdil,
            self._policy,
            repair_cycle=repair_cycle,
        )

        decision: ArbitrationDecision = verdict.decision
        layer0_status = verdict.layer0_status
        reasons = [f"{d.disagreement_class}:{d.resolution}" for d in verdict.diffs]

        if verdict.min_dag_confidence < 0.50:
            decision = "HARD_ABORT"
            layer0_status = "FAIL"
            reasons.append("min_dag_confidence_below_0.50")
        elif decision == "COMMIT_AUTO":
            if verdict.min_dag_confidence < 0.85:
                decision = "ESCALATE_HITL"
                reasons.append("min_dag_confidence_below_0.85")
            elif materiality_tier >= 2:
                decision = "ESCALATE_HITL"
                reasons.append(f"materiality_tier_{materiality_tier}_requires_hitl")

        event_id: Optional[str] = None
        if self._prov_logger is not None:
            event_id = self._prov_logger.emit_activity(
                "h_ver.arbitrate",
                boot_sha256=self._boot_sha256,
                otel_attributes={
                    otel_keys.GEN_AI_PROVIDER_NAME: verifier.model_family,
                    otel_keys.GEN_AI_AGENT_NAME: "h_ver_arbitrator",
                    otel_keys.ADAM_JSONLOGIC_VERSION: verdict.jsonlogic_version,
                    otel_keys.ADAM_MATERIALITY_TIER: materiality_tier,
                    otel_keys.ADAM_LAYER0_VERDICT: layer0_status,
                },
                metadata={
                    "decision": decision,
                    "primary_alias": primary.model_alias,
                    "verifier_alias": verifier.model_alias,
                    "min_dag_confidence": verdict.min_dag_confidence,
                    "repair_cycle": repair_cycle,
                    "reasons": reasons,
                },
            )

        return ArbitrationOutcome(
            decision=decision,
            layer0_status=layer0_status,
            min_dag_confidence=verdict.min_dag_confidence,
            materiality_tier=materiality_tier,
            repair_cycle=repair_cycle,
            primary_family=primary.model_family,
            verifier_family=verifier.model_family,
            jsonlogic_version=verdict.jsonlogic_version,
            escalation_reasons=reasons,
            prov_o_event_id=event_id,
            core_verdict=verdict.model_dump(),
        )
