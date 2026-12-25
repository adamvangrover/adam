"""Seven-stage closed-loop Market Intelligence Harness (Path B).

Stages (each emits a typed, timestamped, SHA-256-sealed ``StageArtifact``; fail-closed):
1. Collect    — deterministic ingestion into bitemporal ``ObservationStore``.
2. Refine     — ticker/CUSIP normalization, dedup, schema validation (quarantine failures).
3. Research   — point-in-time primary-source retrieval via ``ObservationStore.as_of(...)``.
4. Analyze    — deterministic math delegated to ``compute_fn``; LLM/adapter only interprets.
5. Verify     — Layer 0 gate: ``.adam_halt`` latch, store-grounded numbers, policy tripwires.
6. Challenge  — blind A2A cross-family handoff (CoT and self-reported confidence stripped).
7. Assure/Log — escalate unresolved dissent above threshold to HITL; else log to
                ``TrackRecordLedger`` with resolution date for out-of-sample scoring.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from core.provenance.ledger import canonical_json
from src.adam.core.a2a import (
    A2ATask,
    A2ATaskState,
    AgentCard,
    TaskAuthorization,
    strip_for_blind_challenge,
    verify_cross_family,
)
from src.adam.core.adapters.local import FileHaltLatch
from src.adam.core.observation import Observation
from src.adam.core.observation_store import Axis, ObservationStore
from src.adam.core.track_record import ForecastEntry, TrackRecordLedger


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_instrument_id(raw: str) -> str:
    """Normalize ticker/CUSIP while preserving lowercase provider prefixes (e.g. ``fred:DGS10``)."""
    text = raw.strip()
    if ":" in text:
        prefix, _, symbol = text.partition(":")
        return f"{prefix.strip().lower()}:{symbol.strip().upper()}"
    return text.upper()


def _seal(stage: str, status: str, payload: dict[str, Any]) -> StageArtifact:
    ts = _utc_now()
    digest = hashlib.sha256(canonical_json({"stage": stage, "status": status, "payload": payload})).hexdigest()
    return StageArtifact(stage=stage, status=status, timestamp=ts, payload=payload, artifact_sha256=digest)


@dataclass(frozen=True)
class StageArtifact:
    stage: str
    status: str  # PASS | HOLD | FAIL
    timestamp: str
    payload: dict[str, Any]
    artifact_sha256: str


@dataclass
class HarnessRunResult:
    status: str  # PASS | HOLD | FAIL
    stages: list[StageArtifact] = field(default_factory=list)
    quarantined_claims: list[dict[str, Any]] = field(default_factory=list)
    hitl_escalation: Optional[dict[str, Any]] = None
    logged_forecast_id: Optional[str] = None


class MarketIntelligenceHarness:
    """Orchestrates the 7-stage closed loop over existing Path A Iron/Bus/Ledger primitives."""

    def __init__(
        self,
        observation_store: ObservationStore,
        track_record: TrackRecordLedger,
        halt_latch_path: Path | str = ".adam_halt",
    ) -> None:
        self.store = observation_store
        self.track_record = track_record
        self.halt_latch = FileHaltLatch(halt_latch_path)

    def collect(self, observations: Sequence[Observation]) -> StageArtifact:
        """Stage 1: Deterministic bitemporal ingestion."""
        added = self.store.extend(observations)
        problems = self.store.verify()
        status = "FAIL" if problems else "PASS"
        return _seal("collect", status, {
            "submitted": len(observations),
            "appended": added,
            "store_head": self.store.head,
            "integrity_problems": problems,
        })

    def refine(
        self,
        raw_claims: Sequence[Mapping[str, Any]],
        required_fields: Sequence[str] = ("instrument", "claim", "source_uri"),
    ) -> tuple[StageArtifact, list[dict[str, Any]]]:
        """Stage 2: Normalize tickers/CUSIPs, deduplicate, and quarantine invalid records."""
        accepted: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        for raw in raw_claims:
            missing = [f for f in required_fields if not raw.get(f)]
            if missing:
                quarantined.append({"raw": dict(raw), "reason": f"missing fields: {missing}"})
                continue
            norm_inst = _normalize_instrument_id(str(raw["instrument"]))
            claim_text = str(raw["claim"]).strip()
            key = (norm_inst, claim_text.lower())
            if key in seen:
                continue
            seen.add(key)
            cleaned = {**dict(raw), "instrument": norm_inst, "claim": claim_text}
            accepted.append(cleaned)

        status = "PASS" if accepted else "HOLD"
        art = _seal("refine", status, {
            "accepted": accepted,
            "accepted_count": len(accepted),
            "quarantined_count": len(quarantined),
        })
        return art, quarantined

    def research(
        self,
        instrument_id: str,
        fields: Sequence[str],
        valid_at: datetime,
        known_at: datetime,
        axis: Axis = "publication",
    ) -> StageArtifact:
        """Stage 3: Point-in-time primary-source retrieval from ObservationStore."""
        norm_inst = _normalize_instrument_id(instrument_id)
        evidence: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        for fld in fields:
            obs = self.store.as_of(norm_inst, fld, valid_at=valid_at, known_at=known_at, axis=axis)
            if obs is None or obs.value is None:
                missing.append(fld)
                continue
            evidence[fld] = {
                "observation_id": obs.observation_id,
                "value": float(obs.value),
                "unit": obs.unit,
                "epistemic_class": obs.epistemic_class.value,
                "canonical_uri": obs.source.canonical_uri,
            }
        status = "PASS" if evidence and not missing else ("HOLD" if evidence else "FAIL")
        return _seal("research", status, {
            "instrument_id": norm_inst,
            "evidence": evidence,
            "missing_fields": missing,
        })

    def analyze_and_reason(
        self,
        research_artifact: StageArtifact,
        compute_fn: Callable[[dict[str, dict[str, Any]]], dict[str, float]],
        interpret_fn: Callable[[dict[str, dict[str, Any]], dict[str, float]], dict[str, Any]],
    ) -> StageArtifact:
        """Stage 4: Delegate numeric math to compute_fn; interpret_fn formulates outlook."""
        evidence = research_artifact.payload.get("evidence", {})
        computed = compute_fn(evidence)
        for k, v in computed.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                return _seal("analyze", "FAIL", {"error": f"non-finite computed value for {k!r}"})
        interpretation = interpret_fn(evidence, computed)
        return _seal("analyze", "PASS", {
            **interpretation,
            "instrument_id": research_artifact.payload["instrument_id"],
            "computed_metrics": computed,
            "cited_observations": {
                fld: info["observation_id"] for fld, info in evidence.items()
            },
            "cited_values": {fld: info["value"] for fld, info in evidence.items()},
        })

    def verify(
        self,
        analysis_artifact: StageArtifact,
        policy_limits: Optional[Mapping[str, tuple[float, float]]] = None,
    ) -> StageArtifact:
        """Stage 5: Layer 0 deterministic verification against store, latch, and limits."""
        if self.halt_latch.is_halted():
            return _seal("verify", "HOLD", {"violations": ["kill latch .adam_halt active"]})

        violations: list[str] = []
        payload = analysis_artifact.payload
        cited_ids: dict[str, str] = payload.get("cited_observations", {})
        cited_vals: dict[str, float] = payload.get("cited_values", {})

        for fld, oid in cited_ids.items():
            obs = self.store.get(oid)
            if obs is None or obs.value is None:
                violations.append(f"cited observation {oid!r} for {fld!r} missing from store")
            elif fld in cited_vals and not math.isclose(float(obs.value), float(cited_vals[fld]), rel_tol=1e-9):
                violations.append(f"cited value mismatch for {fld!r}: {cited_vals[fld]} != {obs.value}")

        computed = payload.get("computed_metrics", {})
        for metric, (lo, hi) in (policy_limits or {}).items():
            if metric in computed and not (lo <= float(computed[metric]) <= hi):
                violations.append(f"policy tripwire: {metric}={computed[metric]} outside [{lo}, {hi}]")

        kind = payload.get("kind", "binary")
        if kind == "binary":
            p = payload.get("probability")
            if p is None or not (0.0 <= float(p) <= 1.0):
                violations.append(f"invalid binary probability: {p!r}")

        status = "FAIL" if violations else "PASS"
        return _seal("verify", status, {"violations": violations, "checked_citations": len(cited_ids)})

    def challenge(
        self,
        task_id: str,
        analysis_artifact: StageArtifact,
        producer_card: AgentCard,
        challenger_card: AgentCard,
        challenger_fn: Callable[[dict[str, Any]], dict[str, Any]],
        signing_secret: str,
    ) -> tuple[StageArtifact, A2ATask]:
        """Stage 6: Blind A2A cross-family adversarial challenge."""
        verify_cross_family(producer_card, challenger_card, secret=signing_secret)
        auth = TaskAuthorization.issue(
            task_id=task_id,
            producer_id=producer_card.agent_id,
            challenger_id=challenger_card.agent_id,
            scope="blind_challenge",
            secret=signing_secret,
        )
        blind_payload = strip_for_blind_challenge(analysis_artifact.payload)
        task = A2ATask(
            task_id=task_id,
            producer_id=producer_card.agent_id,
            challenger_id=challenger_card.agent_id,
            authorization=auth,
            artifact=blind_payload,
        )
        task.transition(A2ATaskState.WORKING, "dispatched blind artifact")
        if not task.authorization.verify(signing_secret):
            task.transition(A2ATaskState.FAILED, "authorization check failed")
            return _seal("challenge", "FAIL", {"error": "task authorization invalid"}), task

        critique = challenger_fn(blind_payload)
        task.result = critique
        if critique.get("needs_human_input"):
            task.transition(A2ATaskState.INPUT_REQUIRED, "challenger requested HITL")
            status = "HOLD"
        else:
            task.transition(A2ATaskState.COMPLETED, "challenge complete")
            status = "PASS"
        return _seal("challenge", status, {
            "task_id": task.task_id,
            "task_state": task.state.value,
            "challenger_id": challenger_card.agent_id,
            "challenger_family": challenger_card.model_family,
            "critique": critique,
        }), task

    def assure_and_log(
        self,
        forecast_id: str,
        analysis_artifact: StageArtifact,
        verify_artifact: StageArtifact,
        challenge_artifact: StageArtifact,
        producer_card: AgentCard,
        issued_at: datetime,
        resolution_date: datetime,
        dissent_threshold: float = 0.20,
    ) -> tuple[StageArtifact, Optional[dict[str, Any]], Optional[str]]:
        """Stage 7: Enforce Layer 0 verify gate, escalate high dissent to HITL, or log forecast."""
        if self.halt_latch.is_halted():
            return _seal("assure", "HOLD", {"violations": ["kill latch .adam_halt active"]}), None, None
        if verify_artifact.stage != "verify" or verify_artifact.status != "PASS":
            return (
                _seal(
                    "assure",
                    verify_artifact.status if verify_artifact.status in ("HOLD", "FAIL") else "FAIL",
                    {"violations": verify_artifact.payload.get("violations", ["layer 0 verify did not PASS"])},
                ),
                None,
                None,
            )

        ap = analysis_artifact.payload
        critique = challenge_artifact.payload.get("critique", {})
        prod_p = ap.get("probability")
        chal_p = critique.get("counter_probability")
        dissent = abs(float(prod_p) - float(chal_p)) if (prod_p is not None and chal_p is not None) else 0.0
        unresolved = bool(critique.get("falsified")) or dissent >= dissent_threshold

        if unresolved or challenge_artifact.status == "HOLD":
            escalation = {
                "task_id": forecast_id,
                "mode": "BLIND_CHALLENGE_DISSENT",
                "layer0_status": "HOLD",
                "arbitration_decision": "ESCALATE_HITL",
                "allowed_actions": ["APPROVE", "REJECT", "EDIT_WITH_REASON"],
                "status": "PENDING",
                "dissent": round(dissent, 6),
                "falsifying_evidence": critique.get("falsifying_evidence", []),
            }
            return _seal("assure", "HOLD", {"escalation": escalation}), escalation, None

        entry = ForecastEntry(
            forecast_id=forecast_id,
            agent_id=producer_card.agent_id,
            model_family=producer_card.model_family,
            instrument=ap["instrument_id"],
            target=ap["target"],
            kind=ap.get("kind", "binary"),
            probability=prod_p if ap.get("kind", "binary") == "binary" else None,
            ensemble=ap.get("ensemble") if ap.get("kind") == "continuous" else None,
            issued_at=issued_at,
            resolution_date=resolution_date,
            artifact_sha256=analysis_artifact.artifact_sha256,
        )
        self.track_record.log_forecast(entry)
        return _seal("assure", "PASS", {"logged_forecast_id": forecast_id, "dissent": round(dissent, 6)}), None, forecast_id
