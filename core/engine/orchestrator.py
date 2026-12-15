"""Nexus blind-verifier arbitration flow (additive; ``MetaOrchestrator`` dispatch is unchanged).

``h_ctrl.pre_verifier_dispatch`` isolates families and strips CoT/confidence, ``h_ver.arbitrate_pre_stop`` decides,
an ``ESCALATE_HITL`` verdict suspends the DAG through the ``WorkflowOrchestratorPort`` and surfaces the
``hitl_packet``, and human overrides are written back to ``prov_o_audit_trail``.
"""
import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Tuple

from core.engine.harness import h_ctrl, h_ver
from core.engine.harness.h_ver import ArbitrationPolicyConfig, ArbitrationVerdict, CreditClaimSnapshot, PdilResult

HITL_WORKFLOW = "adam.hitl_review"
SUSPENDED = "SUSPENDED_AWAITING_INPUT"
VerifierCall = Callable[[Dict[str, Any]], Awaitable[CreditClaimSnapshot]]
RepairCall = Callable[[ArbitrationVerdict], Awaitable[Tuple[CreditClaimSnapshot, CreditClaimSnapshot]]]


class NexusArbitrationFlow:
    def __init__(self, workflow_port: Any = None, policy: Optional[ArbitrationPolicyConfig] = None,
                 prov_o_audit_trail: Optional[List[Dict[str, Any]]] = None):
        self.workflow_port = workflow_port
        self.policy = policy or ArbitrationPolicyConfig()
        self.prov_o_audit_trail = prov_o_audit_trail if prov_o_audit_trail is not None else []
        self.suspended: Dict[str, Dict[str, Any]] = {}

    async def run(self, primary: CreditClaimSnapshot, primary_payload: Dict[str, Any], verifier_family: str,
                  verifier_call: VerifierCall, pdil_result: PdilResult,
                  repair_call: Optional[RepairCall] = None) -> ArbitrationVerdict:
        blind = h_ctrl.pre_verifier_dispatch(primary.model_family, verifier_family, primary_payload)
        verifier = await verifier_call(blind)
        verdict = h_ver.arbitrate_pre_stop(primary, verifier, pdil_result, self.policy, repair_cycle=0)
        cycle = 0
        while verdict.decision == "REPAIR_TO_H_CTX" and repair_call is not None:
            primary, verifier = await repair_call(verdict)
            cycle += 1
            verdict = h_ver.arbitrate_pre_stop(primary, verifier, pdil_result, self.policy, repair_cycle=cycle)
        self.prov_o_audit_trail.append(verdict.prov_o_record)
        if verdict.decision == "ESCALATE_HITL":
            self.suspend(verdict)
        return verdict

    def suspend(self, verdict: ArbitrationVerdict) -> str:
        """Pause the DAG: hand the ``hitl_packet`` to the durable workflow runtime and hold the run."""
        packet = {**(verdict.hitl_packet or {}), "prov_o_record_sha256": verdict.prov_o_record["adam:recordSha256"]}
        run_id = self.workflow_port.start(HITL_WORKFLOW, packet) if self.workflow_port is not None \
            else f"{HITL_WORKFLOW}-{verdict.prov_o_record['adam:recordSha256'][:12]}"
        self.suspended[run_id] = {"state": SUSPENDED, "hitl_packet": packet}
        return run_id

    def apply_human_override(self, run_id: str, decision: Literal["COMMIT_AUTO", "HARD_ABORT"], reviewer: str,
                             rationale: str) -> Dict[str, Any]:
        if run_id not in self.suspended:
            raise KeyError(f"no suspended arbitration run: {run_id}")
        if not reviewer.strip() or not rationale.strip():
            raise ValueError("human override requires reviewer and rationale")
        held = self.suspended.pop(run_id)
        record = {"@context": h_ver.PROV_CONTEXT, "@type": "prov:Activity", "prov:wasAssociatedWith": reviewer,
                  "prov:used": held["hitl_packet"]["prov_o_record_sha256"], "adam:event": "HITL_OVERRIDE",
                  "adam:decision": decision, "adam:rationale": rationale, "adam:workflow_run_id": run_id,
                  "prov:endedAtTime": datetime.now(timezone.utc).isoformat()}
        record["adam:recordSha256"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        self.prov_o_audit_trail.append(record)
        return record
