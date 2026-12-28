"""h_ver — pre-stop hook: block ungrounded exits; force HITL on high-impact actions and escalations."""
import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from core.engine.harness.policy import POLICY_PATH, HarnessPolicy, VerificationPolicy
from core.schemas.agent_schema import AgentOutput

logger = logging.getLogger(__name__)

CONVICTION_BREACH_EVENT = "CRITICAL_CONVICTION_BREACH"
MODEL_ESTIMATE_TAG = "[MODEL EST.]"
# Whole words only, so "west_texas" and "interest_rate" are not read as estimates.
_ESTIMATE_WORDS = {"est", "estimate", "estimated", "holiday"}
_KEY_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")


def confidence_tier(confidence: float, policy: HarnessPolicy) -> str:
    if confidence >= policy.autonomous_min:
        return "autonomous"
    if confidence >= policy.hitl_min:
        return "hitl_required"
    return "hard_abort"


def provenance_violations(output: AgentOutput) -> List[str]:
    if not output.provenance_trace:
        return ["missing_provenance"]
    if any(not (getattr(h, "jsonLogic_version", None) or "").strip() for h in output.provenance_trace):
        return ["missing_jsonLogic_version"]
    return []


def validate_market_telemetry(metadata: Dict[str, Any]) -> List[str]:
    """Violations for estimate/holiday ``clearing_metrics`` whose ``epistemic_tags`` entry lacks ``[MODEL EST.]``."""
    metrics = metadata.get("clearing_metrics")
    if metrics is None:
        return []
    if not isinstance(metrics, dict):
        return ["malformed_clearing_metrics"]
    tags = metadata.get("epistemic_tags")
    tags = tags if isinstance(tags, dict) else {}
    violations = []
    for key in metrics:
        words = {w.lower() for w in _KEY_WORDS.findall(str(key))}
        tag = tags.get(key)
        labels = tag if isinstance(tag, (list, tuple)) else [tag]
        if words & _ESTIMATE_WORDS and not any(MODEL_ESTIMATE_TAG in str(label) for label in labels):
            violations.append(f"untagged_model_estimate:{key}")
    return violations


def is_high_impact(metadata: Dict[str, Any], policy: VerificationPolicy) -> bool:
    actions = set(policy.high_impact_actions)
    return (str(metadata.get("impact", "")).lower() in policy.hitl_impact_levels
            or metadata.get("action") in actions or metadata.get("next_step") in actions)


def hard_abort_output(reasons: List[str], policy: HarnessPolicy, details: Optional[Dict[str, Any]] = None) -> AgentOutput:
    """Quarantined exit: confidence below the HITL floor, no answer content, no handoff."""
    logger.warning("%s: %s %s", CONVICTION_BREACH_EVENT, reasons, details or {})
    return AgentOutput(
        answer=f"HARD_ABORT: {', '.join(reasons)}",
        confidence=policy.verification.abort_confidence,
        metadata={"confidence_tier": "hard_abort", "hitl_required": False, "event": CONVICTION_BREACH_EVENT,
                  "harness_violations": reasons, **({"harness_details": details} if details else {})},
    )


def pre_stop(output: AgentOutput, policy: HarnessPolicy) -> AgentOutput:
    """Return the output with ``confidence_tier``/``hitl_required`` set, or a hard abort if ungrounded or mistagged."""
    violations = provenance_violations(output) + validate_market_telemetry(output.metadata)
    if violations:
        return hard_abort_output(violations, policy, {"pre_abort_confidence": output.confidence})
    tier = confidence_tier(output.confidence, policy)
    high_impact = is_high_impact(output.metadata, policy.verification)
    escalation = output.metadata.get("next_step") in policy.verification.escalation_steps
    if (high_impact or escalation) and tier == "autonomous":
        tier = "hitl_required"
    metadata = {**output.metadata, "confidence_tier": tier, "hitl_required": tier == "hitl_required",
                "high_impact": high_impact}
    return output.model_copy(update={"metadata": metadata})


# --- Blind-verifier arbitration (additive to ``pre_stop`` above) -------------------------------------
# The decision itself is data: ``arbitration_decision`` in ``adam_os/contexts/governance/rules.jsonLogic``.
REPO_ROOT = POLICY_PATH.parents[1]
ARBITRATION_RULES_PATH = REPO_ROOT / "adam_os" / "contexts" / "governance" / "rules.jsonLogic"
ARBITRATION_RULE = "arbitration_decision"
SECURITY_LOG_ENV = "ADAM_SECURITY_LOG"
DEFAULT_SECURITY_LOG = "logs/security/h_ver_arbitration.jsonl"
PROV_CONTEXT = {"prov": "http://www.w3.org/ns/prov#", "adam": "https://github.com/adamvangrover/adam/ns#"}

Decision = Literal["COMMIT_AUTO", "REPAIR_TO_H_CTX", "ESCALATE_HITL", "HARD_ABORT"]
DisagreementClass = Literal["PDIL_ARITHMETIC", "INPUT_EXTRACTION", "EPISTEMIC", "JUDGMENT", "NARROW_HEADROOM",
                            "SECURITY"]


class CreditClaimSnapshot(BaseModel):
    """Structured claims one model made about one obligor (no CoT, no free text)."""
    model_config = ConfigDict(frozen=True)
    model_alias: str
    model_family: str
    obligor_id: str
    extracted_inputs: Dict[str, float] = Field(default_factory=dict)
    computed_metrics: Dict[str, float] = Field(default_factory=dict, description="LLM arithmetic; PDIL wins.")
    pd_bps: Optional[float] = Field(None, ge=0.0)
    rating_notch: Optional[int] = None
    lme_flag: Optional[bool] = Field(None, description="Liability-management-exercise call.")
    epistemic_violations: List[str] = Field(default_factory=list)
    evidence_artifact_ids: List[str] = Field(default_factory=list)
    dag_confidence: float = Field(..., ge=0.0, le=1.0)


class PdilResult(BaseModel):
    """Deterministic kernel output for the same obligor."""
    model_config = ConfigDict(frozen=True)
    jsonlogic_version: str
    layer0_status: Literal["PASS", "FAIL"] = "PASS"
    metrics: Dict[str, float] = Field(default_factory=dict)
    headroom_pct: float
    sentinel_alert: bool = False


class ArbitrationPolicyConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    jsonlogic_version: str = "v30.1.2"
    policy_theta_bps: float = Field(150.0, gt=0.0)
    headroom_tolerance_pct: float = Field(0.50, ge=0.0)
    narrow_headroom_floor_pct: float = Field(5.0, ge=0.0)
    max_repair_cycles: int = Field(1, ge=0)
    input_tolerance: float = Field(1e-4, ge=0.0)


class DisagreementDiff(BaseModel):
    disagreement_class: DisagreementClass
    field: str
    primary_value: Any = None
    verifier_value: Any = None
    pdil_value: Any = None
    delta: Optional[float] = None
    resolution: Literal["PDIL_OVERRIDE", "REPAIR", "EVIDENCE_GATE_REJECT", "ESCALATE", "HARD_ABORT"]


class ArbitrationVerdict(BaseModel):
    decision: Decision
    layer0_status: Literal["PASS", "HOLD", "FAIL"]
    jsonlogic_version: str
    min_dag_confidence: float
    pdil_headroom_pct: float
    repair_cycle: int
    diffs: List[DisagreementDiff] = Field(default_factory=list)
    hitl_packet: Optional[Dict[str, Any]] = None
    prov_o_record: Dict[str, Any]


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def _confined(rel: str) -> Path:
    path = (REPO_ROOT / rel).resolve()
    if not path.is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(f"path escapes repository root: {rel}")
    return path


def append_security_log(event: Dict[str, Any]) -> str:
    """Append-only, hash-chained security log (each line carries the previous line's hash)."""
    path = _confined(os.environ.get(SECURITY_LOG_ENV) or DEFAULT_SECURITY_LOG)
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = "0" * 64
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        if lines:
            prev = json.loads(lines[-1]).get("adam:recordSha256", prev)
    entry = {**event, "adam:prevSha256": prev}
    entry["adam:recordSha256"] = _canonical_sha256(entry)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
    return entry["adam:recordSha256"]


def _input_diffs(primary: CreditClaimSnapshot, verifier: CreditClaimSnapshot, tol: float) -> List[DisagreementDiff]:
    diffs = []
    for key in sorted(set(primary.extracted_inputs) | set(verifier.extracted_inputs)):
        a, b = primary.extracted_inputs.get(key), verifier.extracted_inputs.get(key)
        delta = None if a is None or b is None else abs(a - b)
        if delta is None or delta > tol:
            diffs.append(DisagreementDiff(disagreement_class="INPUT_EXTRACTION", field=key, primary_value=a,
                                          verifier_value=b, delta=delta, resolution="REPAIR"))
    return diffs


def _arithmetic_diffs(primary: CreditClaimSnapshot, verifier: CreditClaimSnapshot, pdil: PdilResult,
                      policy: ArbitrationPolicyConfig) -> List[DisagreementDiff]:
    """PDIL overrides LLM arithmetic outright: recorded for audit, never re-voted."""
    diffs = []
    for key, truth in sorted(pdil.metrics.items()):
        tol = policy.headroom_tolerance_pct if key == "headroom_pct" else policy.input_tolerance
        for claim, slot in ((primary, "primary_value"), (verifier, "verifier_value")):
            value = claim.computed_metrics.get(key)
            if value is not None and abs(value - truth) > tol:
                diffs.append(DisagreementDiff(disagreement_class="PDIL_ARITHMETIC", field=f"{claim.model_alias}:{key}",
                                              pdil_value=truth, delta=abs(value - truth),
                                              resolution="PDIL_OVERRIDE", **{slot: value}))
    return diffs


def _judgment_diffs(primary: CreditClaimSnapshot, verifier: CreditClaimSnapshot,
                    policy: ArbitrationPolicyConfig) -> Tuple[List[DisagreementDiff], Dict[str, Any]]:
    diffs, signals = [], {"pd_divergence_bps": 0.0, "notch_delta": 0, "lme_split": False}
    if primary.pd_bps is not None and verifier.pd_bps is not None:
        signals["pd_divergence_bps"] = abs(primary.pd_bps - verifier.pd_bps)
        if signals["pd_divergence_bps"] > policy.policy_theta_bps:
            diffs.append(DisagreementDiff(disagreement_class="JUDGMENT", field="pd_bps", primary_value=primary.pd_bps,
                                          verifier_value=verifier.pd_bps, delta=signals["pd_divergence_bps"],
                                          resolution="ESCALATE"))
    if primary.rating_notch is not None and verifier.rating_notch is not None:
        signals["notch_delta"] = abs(primary.rating_notch - verifier.rating_notch)
        if signals["notch_delta"] >= 1:
            diffs.append(DisagreementDiff(disagreement_class="JUDGMENT", field="rating_notch",
                                          primary_value=primary.rating_notch, verifier_value=verifier.rating_notch,
                                          delta=float(signals["notch_delta"]), resolution="ESCALATE"))
    if primary.lme_flag is not None and verifier.lme_flag is not None and primary.lme_flag != verifier.lme_flag:
        signals["lme_split"] = True
        diffs.append(DisagreementDiff(disagreement_class="JUDGMENT", field="lme_flag", primary_value=primary.lme_flag,
                                      verifier_value=verifier.lme_flag, resolution="ESCALATE"))
    return diffs, signals


def _decide(signals: Dict[str, Any]) -> str:
    from json_logic import jsonLogic

    rules = json.loads(ARBITRATION_RULES_PATH.read_text(encoding="utf-8"))
    return str(jsonLogic(rules[ARBITRATION_RULE]["logic"], signals))


def arbitrate_pre_stop(primary: CreditClaimSnapshot, verifier: CreditClaimSnapshot, pdil_result: PdilResult,
                       policy: Optional[ArbitrationPolicyConfig] = None, repair_cycle: int = 0) -> ArbitrationVerdict:
    """Arbitrate a primary/blind-verifier pair against PDIL. Disagreements escalate; they are never averaged."""
    policy = policy or ArbitrationPolicyConfig()
    if primary.model_family.strip().lower() == verifier.model_family.strip().lower():
        raise ValueError(f"verifier family must differ from primary family ({primary.model_family!r})")
    diffs = _arithmetic_diffs(primary, verifier, pdil_result, policy)
    inputs = _input_diffs(primary, verifier, policy.input_tolerance)
    judgment, signals = _judgment_diffs(primary, verifier, policy)
    epistemic = sorted(set(primary.epistemic_violations) | set(verifier.epistemic_violations))
    diffs += inputs + judgment + [DisagreementDiff(disagreement_class="EPISTEMIC", field=v,
                                                   resolution="EVIDENCE_GATE_REJECT") for v in epistemic]
    layer0_fail = pdil_result.layer0_status == "FAIL" or pdil_result.jsonlogic_version != policy.jsonlogic_version
    narrow = pdil_result.headroom_pct < policy.narrow_headroom_floor_pct
    if narrow:
        diffs.append(DisagreementDiff(disagreement_class="NARROW_HEADROOM", field="headroom_pct",
                                      pdil_value=pdil_result.headroom_pct, resolution="ESCALATE"))
    if pdil_result.sentinel_alert or layer0_fail:
        diffs.append(DisagreementDiff(disagreement_class="SECURITY", field="sentinel_alert" if pdil_result.sentinel_alert
                                      else "layer0_status", pdil_value=pdil_result.layer0_status, resolution="HARD_ABORT"))
    signals.update(sentinel_alert=pdil_result.sentinel_alert, layer0_status="FAIL" if layer0_fail else "PASS",
                   epistemic_violation=bool(epistemic), pdil_headroom_pct=pdil_result.headroom_pct,
                   narrow_headroom_floor_pct=policy.narrow_headroom_floor_pct, policy_theta_bps=policy.policy_theta_bps,
                   input_mismatch=bool(inputs), repair_cycle=repair_cycle, max_repair_cycles=policy.max_repair_cycles)
    try:
        decision = _decide(signals)
    except Exception as exc:  # noqa: BLE001 — fail closed when the rules engine is unavailable
        logger.error("arbitration rules unavailable: %s", exc)
        decision = "HARD_ABORT"
    layer0 = "FAIL" if decision == "HARD_ABORT" else ("HOLD" if epistemic else "PASS")
    min_conf = min(primary.dag_confidence, verifier.dag_confidence)
    hitl = None
    if decision == "ESCALATE_HITL":
        hitl = {"obligor_id": primary.obligor_id, "reason_classes": sorted({d.disagreement_class for d in diffs}),
                "diffs": [d.model_dump() for d in diffs], "pdil_metrics": dict(pdil_result.metrics),
                "pdil_headroom_pct": pdil_result.headroom_pct, "repair_cycle": repair_cycle,
                "claims": {"primary": primary.model_dump(), "verifier": verifier.model_dump()},
                "state": "SUSPENDED_AWAITING_INPUT"}
    record = {"@context": PROV_CONTEXT, "@type": "prov:Activity", "prov:wasAssociatedWith": "adam:h_ver.arbitrate",
              "prov:used": [primary.model_alias, verifier.model_alias, pdil_result.jsonlogic_version],
              "prov:endedAtTime": datetime.now(timezone.utc).isoformat(), "adam:obligor_id": primary.obligor_id,
              "adam:decision": decision, "adam:layer0_status": layer0, "adam:repair_cycle": repair_cycle,
              "adam:diff_classes": sorted({d.disagreement_class for d in diffs})}
    record["adam:recordSha256"] = _canonical_sha256(record)
    if decision == "HARD_ABORT":
        record["adam:securityLogSha256"] = append_security_log({**record, "adam:event": CONVICTION_BREACH_EVENT})
    return ArbitrationVerdict(decision=decision, layer0_status=layer0, jsonlogic_version=pdil_result.jsonlogic_version,
                              min_dag_confidence=min_conf, pdil_headroom_pct=pdil_result.headroom_pct,
                              repair_cycle=repair_cycle, diffs=diffs, hitl_packet=hitl, prov_o_record=record)


def pre_stop_completeness_check(
    requested_deliverables: Iterable[str],
    output_text: str,
    explicit_hold_emitted: bool = False,
) -> Dict[str, Any]:
    """Deterministic h_ver pre-stop gate; forces HOLD if any requested deliverable is silently omitted."""
    missing = [
        item for item in requested_deliverables
        if item.lower() not in output_text.lower()
    ]
    if missing and not explicit_hold_emitted:
        return {
            "status": "HOLD",
            "reason": "SILENT_OVERCAUTION_DETECTED",
            "missing_deliverables": missing,
            "action": "Block completion; require explicit abstention or full delivery.",
        }
    return {"status": "PASS", "missing_deliverables": []}
