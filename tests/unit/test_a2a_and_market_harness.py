"""Unit tests for src/adam/core/a2a.py and lab/harness/market_intelligence.py."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from lab.harness import MarketIntelligenceHarness
from src.adam.core.a2a import (
    A2AError,
    A2ATaskState,
    AgentCard,
    CrossFamilyViolation,
    strip_for_blind_challenge,
    verify_cross_family,
)
from src.adam.core.observation import (
    Observation,
    PublicationBasis,
    SourceRef,
    TimeAxes,
    ValueKind,
)
from src.adam.core.observation_store import ObservationStore
from src.adam.core.track_record import TrackRecordLedger

SECRET = "unit-test-a2a-secret"


def _dt(day: int) -> datetime:
    return datetime(2026, 3, day, 12, 0, tzinfo=timezone.utc)


def _obs(inst: str, field: str, val: str, day: int) -> Observation:
    return Observation(
        instrument_id=inst,
        field=field,
        value=Decimal(val),
        unit="bps",
        kind=ValueKind.OBSERVED,
        times=TimeAxes(
            valid_time=_dt(day),
            publication_time=_dt(day),
            publication_basis=PublicationBasis.SOURCE,
            recorded_time=_dt(day),
        ),
        source=SourceRef(
            source_id="feed.market",
            canonical_uri="https://example.com/credit",
            artifact_sha256="c" * 64,
        ),
    )


def test_a2a_cards_signing_and_cross_family_gate():
    prod = AgentCard(agent_id="credit.prod", model_family="anthropic-claude").signed(SECRET)
    same = AgentCard(agent_id="credit.clone", model_family="Anthropic-Claude").signed(SECRET)
    diff = AgentCard(agent_id="credit.chal", model_family="openai-gpt").signed(SECRET)

    assert prod.verify_signature(SECRET)
    assert not prod.verify_signature("wrong-secret")

    verify_cross_family(prod, diff, secret=SECRET)
    with pytest.raises(CrossFamilyViolation):
        verify_cross_family(prod, same, secret=SECRET)
    with pytest.raises(A2AError):
        verify_cross_family(prod, diff, secret="wrong-secret")


def test_strip_for_blind_challenge_removes_cot_and_confidence():
    raw = {
        "instrument_id": "HYG",
        "probability": 0.72,
        "chain_of_thought": "step 1...",
        "confidence": 0.99,
        "nested": {"conviction": 0.95, "reasoning_trace": "secret", "metric": 42},
    }
    blind = strip_for_blind_challenge(raw)
    assert "chain_of_thought" not in blind
    assert "confidence" not in blind
    assert blind["nested"] == {"metric": 42}
    assert blind["probability"] == 0.72


def test_seven_stage_closed_loop_logs_to_track_record(tmp_path: Path):
    store = ObservationStore.open(tmp_path / "obs.jsonl")
    ledger = TrackRecordLedger(tmp_path / "track_record.jsonl")
    harness = MarketIntelligenceHarness(store, ledger, halt_latch_path=tmp_path / ".adam_halt")

    # Stage 1: Collect
    s1 = harness.collect([_obs("ACME_TLB", "spread_bps", "450", day=1)])
    assert s1.status == "PASS"

    # Stage 2: Refine (1 valid, 1 duplicate, 1 malformed -> quarantined)
    s2, quarantined = harness.refine([
        {"instrument": " acme_tlb ", "claim": "Leverage rising", "source_uri": "https://sec.gov/10q"},
        {"instrument": "ACME_TLB", "claim": "leverage rising", "source_uri": "https://sec.gov/10q"},
        {"instrument": "ACME_TLB", "claim": ""},  # missing claim + source_uri
    ])
    assert s2.status == "PASS"
    assert s2.payload["accepted_count"] == 1
    assert len(quarantined) == 1

    # Stage 3: Research
    s3 = harness.research("acme_tlb", ["spread_bps"], valid_at=_dt(1), known_at=_dt(1))
    assert s3.status == "PASS"

    # Stage 4: Analyze & Reason (math delegated to compute_fn)
    s4 = harness.analyze_and_reason(
        s3,
        compute_fn=lambda ev: {"excess_spread": ev["spread_bps"]["value"] - 300.0},
        interpret_fn=lambda ev, comp: {
            "target": "downgrade_flag",
            "kind": "binary",
            "probability": 0.70,
            "chain_of_thought": "internal CoT that must be stripped",
            "confidence": 0.92,
        },
    )
    assert s4.status == "PASS"

    # Stage 5: Verify (Layer 0)
    s5 = harness.verify(s4, policy_limits={"excess_spread": (0.0, 500.0)})
    assert s5.status == "PASS"

    # Stage 6: Blind cross-family Challenge
    producer = AgentCard(agent_id="credit.producer", model_family="claude").signed(SECRET)
    challenger = AgentCard(agent_id="credit.challenger", model_family="gemini").signed(SECRET)
    seen_by_challenger: dict[str, object] = {}

    def challenger_fn(blind_art: dict) -> dict:
        seen_by_challenger.update(blind_art)
        return {"counter_probability": 0.62, "falsified": False}

    s6, task = harness.challenge("task-1", s4, producer, challenger, challenger_fn, SECRET)
    assert s6.status == "PASS"
    assert task.state is A2ATaskState.COMPLETED
    assert "chain_of_thought" not in seen_by_challenger
    assert "confidence" not in seen_by_challenger

    # Stage 7: Assure & Log (dissent 0.08 < 0.20 -> logged to track_record.jsonl)
    s7, escalation, fid = harness.assure_and_log(
        forecast_id="fc-acme-1",
        analysis_artifact=s4,
        verify_artifact=s5,
        challenge_artifact=s6,
        producer_card=producer,
        issued_at=_dt(1),
        resolution_date=_dt(10),
        dissent_threshold=0.20,
    )
    assert s7.status == "PASS"
    assert escalation is None
    assert fid == "fc-acme-1"
    assert ledger.score()["open_forecasts"] == 1


def test_high_dissent_escalates_to_hitl_instead_of_logging(tmp_path: Path):
    store = ObservationStore.open(tmp_path / "obs.jsonl")
    ledger = TrackRecordLedger(tmp_path / "track_record.jsonl")
    harness = MarketIntelligenceHarness(store, ledger, halt_latch_path=tmp_path / ".adam_halt")
    harness.collect([_obs("HYG", "spread_bps", "500", day=1)])
    s3 = harness.research("HYG", ["spread_bps"], valid_at=_dt(1), known_at=_dt(1))
    s4 = harness.analyze_and_reason(
        s3,
        compute_fn=lambda ev: {"spread": ev["spread_bps"]["value"]},
        interpret_fn=lambda ev, comp: {"target": "widening", "kind": "binary", "probability": 0.85},
    )
    s5 = harness.verify(s4)
    producer = AgentCard(agent_id="p1", model_family="claude").signed(SECRET)
    challenger = AgentCard(agent_id="c1", model_family="gpt").signed(SECRET)
    s6, _ = harness.challenge(
        "task-2",
        s4,
        producer,
        challenger,
        lambda art: {"counter_probability": 0.30, "falsified": True, "falsifying_evidence": ["base rate"]},
        SECRET,
    )
    s7, escalation, fid = harness.assure_and_log(
        "fc-hyg-1", s4, s5, s6, producer, issued_at=_dt(1), resolution_date=_dt(10), dissent_threshold=0.20
    )
    assert s7.status == "HOLD"
    assert escalation is not None
    assert escalation["arbitration_decision"] == "ESCALATE_HITL"
    assert fid is None
    assert ledger.score()["total_forecasts"] == 0


def test_narration_cannot_overwrite_deterministic_metrics_or_citations(tmp_path: Path):
    store = ObservationStore.open(tmp_path / "obs.jsonl")
    ledger = TrackRecordLedger(tmp_path / "track_record.jsonl")
    harness = MarketIntelligenceHarness(store, ledger, halt_latch_path=tmp_path / ".adam_halt")
    harness.collect([_obs("HYG", "spread_bps", "500", day=1)])
    s3 = harness.research("HYG", ["spread_bps"], valid_at=_dt(1), known_at=_dt(1))
    s4 = harness.analyze_and_reason(
        s3,
        compute_fn=lambda ev: {"spread": ev["spread_bps"]["value"]},
        interpret_fn=lambda ev, comp: {
            "target": "widening",
            "kind": "binary",
            "probability": 0.6,
            "computed_metrics": {"spread": 1.0},
            "cited_values": {"spread_bps": 1.0},
            "cited_observations": {},
        },
    )
    assert s4.payload["computed_metrics"] == {"spread": 500.0}
    assert s4.payload["cited_values"] == {"spread_bps": 500.0}
    assert "spread_bps" in s4.payload["cited_observations"]


def test_research_preserves_lowercase_provider_prefix_for_fred(tmp_path: Path):
    store = ObservationStore.open(tmp_path / "obs.jsonl")
    ledger = TrackRecordLedger(tmp_path / "track_record.jsonl")
    harness = MarketIntelligenceHarness(store, ledger, halt_latch_path=tmp_path / ".adam_halt")
    harness.collect([_obs("fred:DGS10", "yield_pct", "4.35", day=1)])
    s3 = harness.research("fred:DGS10", ["yield_pct"], valid_at=_dt(1), known_at=_dt(1))
    assert s3.status == "PASS"
    assert s3.payload["instrument_id"] == "fred:DGS10"
    assert s3.payload["evidence"]["yield_pct"]["value"] == 4.35


def test_assure_and_log_blocks_failed_layer0_verify(tmp_path: Path):
    store = ObservationStore.open(tmp_path / "obs.jsonl")
    ledger = TrackRecordLedger(tmp_path / "track_record.jsonl")
    harness = MarketIntelligenceHarness(store, ledger, halt_latch_path=tmp_path / ".adam_halt")
    harness.collect([_obs("HYG", "spread_bps", "900", day=1)])
    s3 = harness.research("HYG", ["spread_bps"], valid_at=_dt(1), known_at=_dt(1))
    s4 = harness.analyze_and_reason(
        s3,
        compute_fn=lambda ev: {"spread": ev["spread_bps"]["value"]},
        interpret_fn=lambda ev, comp: {"target": "widening", "kind": "binary", "probability": 0.6},
    )
    # Policy tripwire fails Layer 0 verify
    s5 = harness.verify(s4, policy_limits={"spread": (0.0, 500.0)})
    assert s5.status == "FAIL"
    producer = AgentCard(agent_id="p1", model_family="claude").signed(SECRET)
    challenger = AgentCard(agent_id="c1", model_family="gpt").signed(SECRET)
    s6, _ = harness.challenge("t3", s4, producer, challenger, lambda art: {"counter_probability": 0.6}, SECRET)
    s7, escalation, fid = harness.assure_and_log(
        "fc-blocked", s4, s5, s6, producer, issued_at=_dt(1), resolution_date=_dt(10)
    )
    assert s7.status == "FAIL"
    assert escalation is None
    assert fid is None
    assert ledger.score()["total_forecasts"] == 0
