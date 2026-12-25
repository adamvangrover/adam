"""Sprint 1: Deterministic Control Kernel — sole authority for state transitions and halt enforcement.

Reuses Path A ``HaltLatchPort`` and ``AuditSinkPort`` without duplicating them.
POSIX exit codes: 0 PASS, 2 HOLD, 4 FAIL (hard abort).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from lab.control_plane.contracts import (
    ApprovalStatus,
    AssuranceSummary,
    AuthoritySummary,
    ControlDecisionSpec,
    ControlPolicy,
    ControlRecord,
    ControlState,
    Layer0Verdict,
    ProvenanceStamp,
    ResourceBudget,
    RunContext,
    StateTransition,
    load_control_policy,
)
from src.adam.core.context_fabric import context_digest
from src.adam.core.ports import AuditSinkPort, HaltLatchPort

EXIT_PASS = 0
EXIT_HOLD = 2
EXIT_FAIL = 4

ALLOWED_TRANSITIONS: dict[ControlState, frozenset[ControlState]] = {
    ControlState.RECEIVED: frozenset({ControlState.OBSERVING, ControlState.HELD, ControlState.ABORTED}),
    ControlState.OBSERVING: frozenset({ControlState.PLANNING, ControlState.HELD, ControlState.ABORTED}),
    ControlState.PLANNING: frozenset({ControlState.AUTHORIZING, ControlState.HELD, ControlState.ABORTED}),
    ControlState.AUTHORIZING: frozenset(
        {ControlState.EXECUTING, ControlState.WAITING_FOR_APPROVAL, ControlState.HELD, ControlState.ABORTED}
    ),
    ControlState.WAITING_FOR_APPROVAL: frozenset({ControlState.EXECUTING, ControlState.HELD, ControlState.ABORTED}),
    ControlState.EXECUTING: frozenset(
        {ControlState.VERIFYING, ControlState.AUTHORIZING, ControlState.HELD, ControlState.ABORTED}
    ),
    ControlState.VERIFYING: frozenset(
        {
            ControlState.COMPLETED,
            ControlState.PLANNING,
            ControlState.WAITING_FOR_APPROVAL,
            ControlState.HELD,
            ControlState.ABORTED,
        }
    ),
    ControlState.HELD: frozenset({ControlState.AUTHORIZING, ControlState.ABORTED}),
    ControlState.COMPLETED: frozenset(),
    ControlState.ABORTED: frozenset(),
}


class ControlTransitionError(RuntimeError):
    """Raised when a caller attempts an illegal or unpreconditioned state transition."""


@dataclass(frozen=True)
class KernelOutcome:
    record: ControlRecord
    exit_code: int


class ControlKernel:
    """Deterministic supervisory state machine for a single governed run."""

    def __init__(
        self,
        run: RunContext,
        halt_latch: HaltLatchPort,
        audit_sink: AuditSinkPort,
        budget: Optional[ResourceBudget] = None,
        policy: Optional[ControlPolicy] = None,
        variant_sha256: Optional[str] = None,
    ) -> None:
        self.run = run
        self.halt_latch = halt_latch
        self.audit_sink = audit_sink
        self.policy = policy or load_control_policy()
        self.budget = budget or self.policy.resource_defaults
        self.variant_sha256 = variant_sha256 or context_digest(
            {"policy_version": self.policy.policy_version, "run_id": run.run_id}
        )
        self.state: ControlState = ControlState.RECEIVED
        self._authorized: bool = False
        self._approval_required: bool = run.impact_level in self.policy.high_impact_levels
        self._approval_status: ApprovalStatus = (
            ApprovalStatus.PENDING if self._approval_required else ApprovalStatus.NOT_REQUIRED
        )
        self._approved_by: Optional[str] = None
        self._last_assurance: AssuranceSummary = AssuranceSummary()
        self._history: list[ControlRecord] = []

    @property
    def history(self) -> tuple[ControlRecord, ...]:
        return tuple(self._history)

    @property
    def is_terminal(self) -> bool:
        return self.state in (ControlState.COMPLETED, ControlState.ABORTED)

    def _emit(
        self,
        to_state: ControlState,
        action: str,
        reason_code: str,
        *,
        assurance: Optional[AssuranceSummary] = None,
        planner_variant_sha256: Optional[str] = None,
        selected_workflow_sha256: Optional[str] = None,
        context_sha256: Optional[str] = None,
    ) -> KernelOutcome:
        effective_assurance = assurance or self._last_assurance
        record = ControlRecord(
            run=self.run,
            state=StateTransition(from_state=self.state, to_state=to_state),
            decision=ControlDecisionSpec(
                action=action,
                reason_code=reason_code,
                planner_variant_sha256=planner_variant_sha256,
                selected_workflow_sha256=selected_workflow_sha256,
            ),
            resources=self.budget,
            assurance=effective_assurance,
            authority=AuthoritySummary(
                policy_version=self.policy.policy_version,
                approval_required=self._approval_required,
                approval_status=self._approval_status,
                approved_by=self._approved_by,
            ),
            provenance=ProvenanceStamp(
                variant_sha256=self.variant_sha256,
                context_sha256=context_sha256,
                jsonlogic_version=self.policy.jsonlogic_version,
            ),
        )
        self.state = to_state
        self._last_assurance = effective_assurance
        self._history.append(record)
        self.audit_sink.append(record.to_prov_dict())
        exit_code = EXIT_FAIL if to_state == ControlState.ABORTED else (
            EXIT_HOLD if to_state in (ControlState.HELD, ControlState.WAITING_FOR_APPROVAL) else EXIT_PASS
        )
        return KernelOutcome(record=record, exit_code=exit_code)

    def _check_halt(self, target: ControlState, context_sha256: Optional[str] = None) -> Optional[KernelOutcome]:
        if target == ControlState.ABORTED:
            return None
        if self.halt_latch.is_halted():
            reason = self.halt_latch.reason() or "HALT_LATCH_ACTIVE"
            return self._emit(
                ControlState.HELD,
                action="HALT_ENFORCED",
                reason_code=f"HALT_LATCH_ACTIVE:{reason}",
                assurance=AssuranceSummary(
                    layer0_verdict=Layer0Verdict.HOLD,
                    evidence_status=self._last_assurance.evidence_status,
                    findings=(reason,),
                ),
                context_sha256=context_sha256,
            )
        return None

    def transition(
        self,
        to_state: ControlState,
        action: str,
        reason_code: str,
        *,
        assurance: Optional[AssuranceSummary] = None,
        planner_variant_sha256: Optional[str] = None,
        selected_workflow_sha256: Optional[str] = None,
        context_sha256: Optional[str] = None,
    ) -> KernelOutcome:
        if self.is_terminal:
            raise ControlTransitionError(f"cannot transition from terminal state {self.state.value} to {to_state.value}")

        halted = self._check_halt(to_state, context_sha256=context_sha256)
        if halted is not None:
            return halted

        if to_state not in ALLOWED_TRANSITIONS[self.state]:
            raise ControlTransitionError(f"illegal transition {self.state.value} -> {to_state.value}")

        if to_state == ControlState.EXECUTING:
            if not self._authorized:
                raise ControlTransitionError("cannot enter EXECUTING without authorization")
            if self._approval_required and self._approval_status != ApprovalStatus.APPROVED:
                raise ControlTransitionError("cannot enter EXECUTING without required human approval")

        if to_state == ControlState.COMPLETED:
            eff = assurance or self._last_assurance
            if eff.layer0_verdict != Layer0Verdict.PASS or eff.evidence_status != "GROUNDED":
                raise ControlTransitionError(
                    "cannot enter COMPLETED without Layer 0 PASS and GROUNDED evidence verification"
                )

        return self._emit(
            to_state,
            action=action,
            reason_code=reason_code,
            assurance=assurance,
            planner_variant_sha256=planner_variant_sha256,
            selected_workflow_sha256=selected_workflow_sha256,
            context_sha256=context_sha256,
        )

    def authorize(
        self,
        *,
        confidence: float,
        policy_violations: tuple[str, ...] = (),
        planner_variant_sha256: Optional[str] = None,
        selected_workflow_sha256: Optional[str] = None,
        context_sha256: Optional[str] = None,
    ) -> KernelOutcome:
        """Evaluate authorization from AUTHORIZING state; enforces confidence tiers, policy, and HITL."""
        if self.state != ControlState.AUTHORIZING:
            raise ControlTransitionError(f"authorize() requires AUTHORIZING state, currently {self.state.value}")

        halted = self._check_halt(ControlState.EXECUTING, context_sha256=context_sha256)
        if halted is not None:
            return halted

        if policy_violations:
            self._authorized = False
            return self._emit(
                ControlState.ABORTED,
                action="REJECT_POLICY",
                reason_code="POLICY_VIOLATION",
                assurance=AssuranceSummary(
                    layer0_verdict=Layer0Verdict.FAIL,
                    evidence_status="FAILED",
                    findings=policy_violations,
                ),
                planner_variant_sha256=planner_variant_sha256,
                selected_workflow_sha256=selected_workflow_sha256,
                context_sha256=context_sha256,
            )

        if confidence < self.policy.confidence_tiers.hitl_min:
            self._authorized = False
            return self._emit(
                ControlState.ABORTED,
                action="HARD_ABORT_CONFIDENCE",
                reason_code="CONFIDENCE_BELOW_FLOOR",
                assurance=AssuranceSummary(
                    layer0_verdict=Layer0Verdict.FAIL,
                    layer1_score=confidence,
                    evidence_status="FAILED",
                    findings=(f"confidence {confidence:.3f} < hitl_min {self.policy.confidence_tiers.hitl_min}",),
                ),
                planner_variant_sha256=planner_variant_sha256,
                selected_workflow_sha256=selected_workflow_sha256,
                context_sha256=context_sha256,
            )

        needs_hitl = (
            self.run.impact_level in self.policy.high_impact_levels
            or confidence < self.policy.confidence_tiers.autonomous_min
        )
        self._authorized = True
        if needs_hitl and self._approval_status != ApprovalStatus.APPROVED:
            self._approval_required = True
            self._approval_status = ApprovalStatus.PENDING
            return self._emit(
                ControlState.WAITING_FOR_APPROVAL,
                action="REQUEST_APPROVAL",
                reason_code="HITL_REQUIRED",
                assurance=AssuranceSummary(layer0_verdict=Layer0Verdict.PENDING, layer1_score=confidence),
                planner_variant_sha256=planner_variant_sha256,
                selected_workflow_sha256=selected_workflow_sha256,
                context_sha256=context_sha256,
            )

        return self._emit(
            ControlState.EXECUTING,
            action="EXECUTE_WORKFLOW",
            reason_code="POLICY_ELIGIBLE",
            assurance=AssuranceSummary(layer0_verdict=Layer0Verdict.PENDING, layer1_score=confidence),
            planner_variant_sha256=planner_variant_sha256,
            selected_workflow_sha256=selected_workflow_sha256,
            context_sha256=context_sha256,
        )

    def record_approval(
        self,
        *,
        approved: bool,
        approver: str,
        context_sha256: Optional[str] = None,
    ) -> KernelOutcome:
        if self.state != ControlState.WAITING_FOR_APPROVAL:
            raise ControlTransitionError(f"record_approval() requires WAITING_FOR_APPROVAL, got {self.state.value}")

        halted = self._check_halt(ControlState.EXECUTING, context_sha256=context_sha256)
        if halted is not None:
            return halted

        self._approved_by = approver
        if approved:
            self._approval_status = ApprovalStatus.APPROVED
            return self._emit(
                ControlState.EXECUTING,
                action="EXECUTE_WORKFLOW",
                reason_code="APPROVAL_GRANTED",
                context_sha256=context_sha256,
            )
        self._approval_status = ApprovalStatus.REJECTED
        self._authorized = False
        return self._emit(
            ControlState.ABORTED,
            action="REJECT_APPROVAL",
            reason_code="APPROVAL_DENIED",
            assurance=AssuranceSummary(
                layer0_verdict=Layer0Verdict.FAIL,
                evidence_status="FAILED",
                findings=(f"approval denied by {approver}",),
            ),
            context_sha256=context_sha256,
        )

    def request_budget_extension(
        self,
        new_budget: ResourceBudget,
        *,
        reason_code: str = "BUDGET_EXTENSION_REQUESTED",
        context_sha256: Optional[str] = None,
    ) -> KernelOutcome:
        """Budget extension forces re-entry into AUTHORIZING; cannot extend silently inside EXECUTING."""
        if self.state != ControlState.EXECUTING:
            raise ControlTransitionError(f"budget extension requires EXECUTING state, got {self.state.value}")
        halted = self._check_halt(ControlState.AUTHORIZING, context_sha256=context_sha256)
        if halted is not None:
            return halted
        self._authorized = False
        self.budget = new_budget
        return self.transition(
            ControlState.AUTHORIZING,
            action="REAUTHORIZE_BUDGET",
            reason_code=reason_code,
            context_sha256=context_sha256,
        )
