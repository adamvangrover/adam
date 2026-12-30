"""Semantic meaning-gap gate and compact REVIEW_PACKET.json builder.

Mechanical verification proves an untrusted derivation satisfies the pinned formal
specification using only allowlisted primitives; it does *not* prove that the formal
specification faithfully reflects business or legal intent.

Enforcement rules (aligned with ADAM CONSTITUTION.md Part II):
- Kill latch (``HALTED``) -> ``HOLD`` / ``ESCALATE_HITL`` (exit ``2``).
- Mechanical ``FAIL`` -> ``FAIL`` / ``HARD_ABORT`` (exit ``4``); human sign-off can
  never override a Layer 0 / mechanical ``FAIL``.
- Mechanical ``DECLINED_CAPACITY`` -> ``HOLD`` / ``ESCALATE_HITL`` (exit ``2``).
- Mechanical ``PASS`` without a matching ``SemanticAttestation`` -> ``HOLD`` /
  ``ESCALATE_HITL`` (exit ``2``).
- Materiality Tier >= 2 actions require ``reviewer_kind == "human"`` to unlock
  ``PASS`` / ``COMMIT_AUTO``; cross-family model attestation alone stays ``HOLD``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .comparator import build_prov_o_trace
from .schemas import (
    ChallengeSpec,
    ComparatorConfig,
    SemanticAttestation,
    SpecReviewPacket,
    VerificationVerdict,
)

EXIT_PASS = 0
EXIT_HOLD = 2
EXIT_FAIL = 4


def verdict_exit_code(verdict: VerificationVerdict) -> int:
    """Map a ``VerificationVerdict`` to ADAM's canonical POSIX exit code (0/2/4)."""
    if verdict.halted or verdict.layer0_status == "HOLD":
        return EXIT_HOLD
    if verdict.layer0_status == "PASS" and verdict.decision == "COMMIT_AUTO":
        return EXIT_PASS
    return EXIT_FAIL


def _with_gate_outcome(
    verdict: VerificationVerdict,
    *,
    layer0_status: str,
    decision: str,
    semantic_attested: bool,
    escalation_reasons: tuple[str, ...],
    attestation: SemanticAttestation | None = None,
) -> VerificationVerdict:
    checker_names = [res.checker_name for res in verdict.checker_results]
    trace: dict[str, Any] = build_prov_o_trace(
        challenge_sha256=verdict.challenge_sha256,
        export_sha256=verdict.export_sha256,
        layer0_status=layer0_status,
        decision=decision,
        mechanical_status=verdict.mechanical_status,
        checker_names=checker_names,
        halted=verdict.halted,
        halt_reason=verdict.halt_reason,
    )
    if attestation is not None:
        trace["adam:semantic_reviewer_id"] = attestation.reviewer_id
        trace["adam:semantic_reviewer_kind"] = attestation.reviewer_kind
        trace["adam:semantic_reviewer_family"] = attestation.reviewer_family
        trace["adam:semantic_attested"] = semantic_attested
    return verdict.model_copy(
        update={
            "layer0_status": layer0_status,
            "decision": decision,
            "semantic_attested": semantic_attested,
            "escalation_reasons": escalation_reasons,
            "prov_o_trace": trace,
        }
    )


def apply_semantic_gate(
    verdict: VerificationVerdict,
    attestation: SemanticAttestation | None,
    *,
    producer_family: str | None = None,
) -> VerificationVerdict:
    """Apply the semantic meaning-gap gate on top of a mechanical verification verdict."""
    if verdict.halted or verdict.mechanical_status == "HALTED":
        return _with_gate_outcome(
            verdict,
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            semantic_attested=False,
            escalation_reasons=verdict.escalation_reasons or ("kill_latch_active",),
        )

    if verdict.mechanical_status == "FAIL":
        # CONSTITUTION.md Part II: human approval can never override a Layer 0 FAIL.
        return _with_gate_outcome(
            verdict,
            layer0_status="FAIL",
            decision="HARD_ABORT",
            semantic_attested=False,
            escalation_reasons=verdict.escalation_reasons or ("mechanical_verification_failed",),
        )

    if verdict.mechanical_status == "DECLINED_CAPACITY":
        return _with_gate_outcome(
            verdict,
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            semantic_attested=False,
            escalation_reasons=verdict.escalation_reasons or ("declined_capacity",),
        )

    if not verdict.mechanical_passed:
        return _with_gate_outcome(
            verdict,
            layer0_status="FAIL",
            decision="HARD_ABORT",
            semantic_attested=False,
            escalation_reasons=verdict.escalation_reasons or ("mechanical_verification_failed",),
        )

    if attestation is None:
        return _with_gate_outcome(
            verdict,
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            semantic_attested=False,
            escalation_reasons=("semantic_attestation_missing",),
        )

    if attestation.challenge_sha256 != verdict.challenge_sha256:
        return _with_gate_outcome(
            verdict,
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            semantic_attested=False,
            escalation_reasons=(
                f"semantic_attestation_challenge_sha256_mismatch:"
                f"expected={verdict.challenge_sha256}:got={attestation.challenge_sha256}",
            ),
            attestation=attestation,
        )

    if not attestation.attests_semantic_fidelity:
        return _with_gate_outcome(
            verdict,
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            semantic_attested=False,
            escalation_reasons=("semantic_fidelity_not_attested",),
            attestation=attestation,
        )

    if (
        attestation.reviewer_kind == "cross_family_model"
        and producer_family is not None
        and producer_family.strip().lower() == attestation.reviewer_family.strip().lower()
    ):
        return _with_gate_outcome(
            verdict,
            layer0_status="FAIL",
            decision="HARD_ABORT",
            semantic_attested=False,
            escalation_reasons=(
                f"cross_family_violation:producer={producer_family}:"
                f"reviewer={attestation.reviewer_family}",
            ),
            attestation=attestation,
        )

    if verdict.materiality_tier >= 2 and attestation.reviewer_kind != "human":
        return _with_gate_outcome(
            verdict,
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            semantic_attested=False,
            escalation_reasons=(
                f"tier{verdict.materiality_tier}_requires_human_signoff:"
                f"got={attestation.reviewer_kind}",
            ),
            attestation=attestation,
        )

    return _with_gate_outcome(
        verdict,
        layer0_status="PASS",
        decision="COMMIT_AUTO",
        semantic_attested=True,
        escalation_reasons=(),
        attestation=attestation,
    )


def build_review_packet(
    challenge_spec: ChallengeSpec,
    comparator_config: ComparatorConfig,
    verdict: VerificationVerdict,
) -> SpecReviewPacket:
    """Build a compact REVIEW_PACKET exposing only spec, allowlist policy, and checker summaries."""
    return SpecReviewPacket(
        challenge_sha256=verdict.challenge_sha256,
        export_sha256=verdict.export_sha256,
        materiality_tier=challenge_spec.materiality_tier,
        requires_human_signoff=challenge_spec.materiality_tier >= 2,
        layer0_status=verdict.layer0_status,
        decision=verdict.decision,
        mechanical_status=verdict.mechanical_status,
        challenge_spec=challenge_spec,
        comparator_config=comparator_config,
        checker_results=verdict.checker_results,
        escalation_reasons=verdict.escalation_reasons,
        prov_o_trace=verdict.prov_o_trace,
    )


def write_review_packet(packet: SpecReviewPacket, out_path: Path) -> Path:
    """Write a deterministic REVIEW_PACKET.json file for human or cross-family review."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(
        packet.model_dump(mode="json"),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
    )
    out_path.write_text(f"{rendered}\n", encoding="utf-8")
    return out_path
