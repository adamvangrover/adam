"""Sprint 1 unit tests: Control Kernel state machine, invariants, and fail-closed halt latch."""

import pytest

from lab.control_plane.contracts import (
    AssuranceSummary,
    ControlState,
    Layer0Verdict,
    ResourceBudget,
    RunContext,
)
from lab.control_plane.kernel import (
    EXIT_FAIL,
    EXIT_HOLD,
    EXIT_PASS,
    ControlKernel,
    ControlTransitionError,
)
from src.adam.core.adapters.local import FileHaltLatch, InMemoryAuditSink


def _run(impact: str = "low") -> RunContext:
    return RunContext(run_id="ADAM-CTRL-001", task_id="T-001", impact_level=impact)


def test_happy_path_autonomous_lifecycle_emits_prov_o_audit(tmp_path):
    latch = FileHaltLatch(tmp_path / ".adam_halt")
    sink = InMemoryAuditSink()
    kernel = ControlKernel(_run("low"), halt_latch=latch, audit_sink=sink)

    assert kernel.transition(ControlState.OBSERVING, "SENSE", "START").exit_code == EXIT_PASS
    assert kernel.transition(ControlState.PLANNING, "PLAN", "CONTEXT_READY").exit_code == EXIT_PASS
    assert kernel.transition(ControlState.AUTHORIZING, "SUBMIT_PLAN", "PLAN_READY").exit_code == EXIT_PASS
    auth = kernel.authorize(confidence=0.92)
    assert auth.record.state.to_state == ControlState.EXECUTING
    assert auth.exit_code == EXIT_PASS

    assert kernel.transition(ControlState.VERIFYING, "VERIFY", "EXEC_DONE").exit_code == EXIT_PASS
    done = kernel.transition(
        ControlState.COMPLETED,
        "COMPLETE",
        "VERIFIED_PASS",
        assurance=AssuranceSummary(layer0_verdict=Layer0Verdict.PASS, layer1_score=0.94, evidence_status="GROUNDED"),
    )
    assert done.exit_code == EXIT_PASS
    assert kernel.state == ControlState.COMPLETED
    assert len(sink.records) == 6
    assert all(r["@type"] == "prov:Activity" for r in sink.records)


def test_no_execution_without_authorization(tmp_path):
    kernel = ControlKernel(_run(), FileHaltLatch(tmp_path / ".adam_halt"), InMemoryAuditSink())
    kernel.transition(ControlState.OBSERVING, "SENSE", "START")
    kernel.transition(ControlState.PLANNING, "PLAN", "CTX")
    kernel.transition(ControlState.AUTHORIZING, "SUBMIT", "PLAN")
    with pytest.raises(ControlTransitionError, match="without authorization"):
        kernel.transition(ControlState.EXECUTING, "BYPASS", "UNAUTH")


def test_no_completion_without_verification(tmp_path):
    kernel = ControlKernel(_run(), FileHaltLatch(tmp_path / ".adam_halt"), InMemoryAuditSink())
    kernel.transition(ControlState.OBSERVING, "SENSE", "START")
    kernel.transition(ControlState.PLANNING, "PLAN", "CTX")
    kernel.transition(ControlState.AUTHORIZING, "SUBMIT", "PLAN")
    kernel.authorize(confidence=0.95)
    with pytest.raises(ControlTransitionError, match="illegal transition"):
        kernel.transition(ControlState.COMPLETED, "SKIP_VERIFY", "UNVERIFIED")

    kernel.transition(ControlState.VERIFYING, "VERIFY", "DONE")
    with pytest.raises(ControlTransitionError, match="Layer 0 PASS and GROUNDED"):
        kernel.transition(
            ControlState.COMPLETED,
            "COMPLETE",
            "UNGROUNDED",
            assurance=AssuranceSummary(layer0_verdict=Layer0Verdict.PASS, evidence_status="UNGROUNDED"),
        )


def test_halt_latch_forces_held_fail_closed(tmp_path):
    halt_file = tmp_path / ".adam_halt"
    halt_file.write_text("emergency market halt", encoding="utf-8")
    sink = InMemoryAuditSink()
    kernel = ControlKernel(_run(), FileHaltLatch(halt_file), sink)

    out = kernel.transition(ControlState.OBSERVING, "SENSE", "START")
    assert out.exit_code == EXIT_HOLD
    assert kernel.state == ControlState.HELD
    assert "emergency market halt" in out.record.decision.reason_code
    assert len(sink.records) == 1


def test_high_impact_requires_human_approval(tmp_path):
    kernel = ControlKernel(_run("high"), FileHaltLatch(tmp_path / ".adam_halt"), InMemoryAuditSink())
    kernel.transition(ControlState.OBSERVING, "SENSE", "START")
    kernel.transition(ControlState.PLANNING, "PLAN", "CTX")
    kernel.transition(ControlState.AUTHORIZING, "SUBMIT", "PLAN")

    out = kernel.authorize(confidence=0.95)
    assert out.exit_code == EXIT_HOLD
    assert kernel.state == ControlState.WAITING_FOR_APPROVAL

    resumed = kernel.record_approval(approved=True, approver="risk_officer_01")
    assert resumed.exit_code == EXIT_PASS
    assert kernel.state == ControlState.EXECUTING
    assert resumed.record.authority.approved_by == "risk_officer_01"


def test_no_retry_after_terminal_hard_abort(tmp_path):
    kernel = ControlKernel(_run(), FileHaltLatch(tmp_path / ".adam_halt"), InMemoryAuditSink())
    kernel.transition(ControlState.OBSERVING, "SENSE", "START")
    kernel.transition(ControlState.PLANNING, "PLAN", "CTX")
    kernel.transition(ControlState.AUTHORIZING, "SUBMIT", "PLAN")

    aborted = kernel.authorize(confidence=0.30)
    assert aborted.exit_code == EXIT_FAIL
    assert kernel.state == ControlState.ABORTED
    with pytest.raises(ControlTransitionError, match="terminal state"):
        kernel.transition(ControlState.PLANNING, "RETRY", "RETRY_AFTER_ABORT")


def test_budget_extension_requires_fresh_authorization(tmp_path):
    kernel = ControlKernel(_run(), FileHaltLatch(tmp_path / ".adam_halt"), InMemoryAuditSink())
    kernel.transition(ControlState.OBSERVING, "SENSE", "START")
    kernel.transition(ControlState.PLANNING, "PLAN", "CTX")
    kernel.transition(ControlState.AUTHORIZING, "SUBMIT", "PLAN")
    kernel.authorize(confidence=0.90)

    ext = kernel.request_budget_extension(ResourceBudget(token_budget=80000))
    assert kernel.state == ControlState.AUTHORIZING
    assert ext.record.resources.token_budget == 80000

    with pytest.raises(ControlTransitionError, match="without authorization"):
        kernel.transition(ControlState.EXECUTING, "RESUME", "NO_REAUTH")

    reauth = kernel.authorize(confidence=0.91)
    assert reauth.exit_code == EXIT_PASS
    assert kernel.state == ControlState.EXECUTING


def test_budget_extension_under_halt_preserves_budget(tmp_path):
    halt_file = tmp_path / ".adam_halt"
    kernel = ControlKernel(_run(), FileHaltLatch(halt_file), InMemoryAuditSink())
    kernel.transition(ControlState.OBSERVING, "SENSE", "START")
    kernel.transition(ControlState.PLANNING, "PLAN", "CTX")
    kernel.transition(ControlState.AUTHORIZING, "SUBMIT", "PLAN")
    kernel.authorize(confidence=0.90)
    original_budget = kernel.budget

    halt_file.write_text("halt before budget bump", encoding="utf-8")
    out = kernel.request_budget_extension(ResourceBudget(token_budget=99999))
    assert out.exit_code == EXIT_HOLD
    assert kernel.state == ControlState.HELD
    assert kernel.budget == original_budget
    assert out.record.resources == original_budget
