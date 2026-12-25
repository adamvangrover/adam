"""Unit tests for evals/calibration trackers and src/adam/core/track_record.py."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from evals.calibration import (
    abstention_metrics,
    brier_decomposition,
    brier_score,
    brier_skill_score,
    crps_ensemble,
    crps_skill_score,
    expected_calibration_error,
    mean_brier,
    page_hinkley_drift,
    population_stability_index,
    rolling_score_drift,
)
from src.adam.core.observation import (
    Observation,
    PublicationBasis,
    SourceRef,
    TimeAxes,
    ValueKind,
)
from src.adam.core.observation_store import ObservationStore, StoreIntegrityError
from src.adam.core.track_record import ForecastEntry, TrackRecordLedger


def _dt(day: int, month: int = 1, year: int = 2026) -> datetime:
    return datetime(year, month, day, 12, 0, tzinfo=timezone.utc)


def test_brier_and_murphy_decomposition():
    probs = [0.9, 0.8, 0.2, 0.1]
    outcomes = [1, 1, 0, 0]
    assert brier_score(0.8, 1) == pytest.approx(0.04)
    assert mean_brier(probs, outcomes) == pytest.approx(0.025)
    assert brier_skill_score(probs, outcomes, base_rate=0.5) == pytest.approx(0.9)
    decomp = brier_decomposition(probs, outcomes, n_bins=10)
    assert decomp["brier"] == pytest.approx(
        decomp["reliability"] - decomp["resolution"] + decomp["uncertainty"], abs=1e-9
    )


def test_crps_and_crpss():
    assert crps_ensemble([10.0, 10.0], 10.0) == pytest.approx(0.0)
    sharp = crps_ensemble([9.8, 10.0, 10.2], 10.0)
    wide = crps_ensemble([5.0, 10.0, 15.0], 10.0)
    assert sharp < wide
    skill = crps_skill_score(
        [[9.8, 10.0, 10.2], [19.8, 20.0, 20.2]],
        [10.0, 20.0],
        climatology_ensemble=[10.0, 20.0],
    )
    assert skill > 0.8


def test_ece_uniform_and_quantile():
    probs = [0.1, 0.1, 0.9, 0.9]
    outcomes = [0, 0, 1, 1]
    res = expected_calibration_error(probs, outcomes, n_bins=10, strategy="uniform")
    assert res["ece"] == pytest.approx(0.1)
    assert res["mce"] == pytest.approx(0.1)
    q_res = expected_calibration_error(probs, outcomes, n_bins=2, strategy="quantile")
    assert q_res["ece"] == pytest.approx(0.1)
    assert len(q_res["bins"]) == 2


def test_abstention_metrics():
    preds = [0.9, 0.1, None, None]
    outcomes = [1, 0, 1, 0]
    m = abstention_metrics(preds, outcomes, base_rate=0.5)
    assert m["coverage"] == pytest.approx(0.5)
    assert m["abstention_rate"] == pytest.approx(0.5)
    assert m["selective_brier"] == pytest.approx(0.01)
    assert m["abstention_gain"] > 0.0
    assert m["aurc"] == pytest.approx(0.01)


def test_distribution_shift_trackers():
    ref = [0.1, 0.2, 0.3, 0.4, 0.5] * 4
    shifted = [0.7, 0.8, 0.85, 0.9, 0.95] * 4
    psi_same = population_stability_index(ref, ref)
    psi_diff = population_stability_index(ref, shifted)
    assert psi_same["severity"] == "ok"
    assert psi_diff["severity"] == "alert"

    scores = [0.05] * 12 + [0.40] * 5
    roll = rolling_score_drift(scores, baseline_window=10, recent_window=5, threshold_sigma=2.0)
    assert roll["drift_detected"] is True
    ph = page_hinkley_drift([0.05] * 10 + [0.40] * 10, delta=0.005, threshold=0.15, min_samples=8)
    assert ph["drift_detected"] is True
    assert ph["change_index"] is not None


def test_track_record_rejects_self_reported_confidence():
    with pytest.raises(ValueError, match="self-reported confidence"):
        ForecastEntry(
            forecast_id="f-bad",
            agent_id="macro.v1",
            model_family="claude",
            instrument="HYG",
            target="spread_widening",
            kind="binary",
            probability=0.7,
            issued_at=_dt(1),
            resolution_date=_dt(5),
            confidence=0.95,
        )


def test_track_record_end_to_end_with_bitemporal_observation_store(tmp_path: Path):
    ledger_path = tmp_path / "track_record.jsonl"
    obs_path = tmp_path / "observations.jsonl"
    ledger = TrackRecordLedger(ledger_path)
    store = ObservationStore.open(obs_path)

    # Log 2 binary forecasts + 1 abstained + 1 continuous forecast
    ledger.log_forecast(
        ForecastEntry(
            forecast_id="f-1",
            agent_id="macro.agent",
            model_family="claude",
            instrument="CDX_HY",
            target="widening_flag",
            kind="binary",
            probability=0.85,
            issued_at=_dt(1),
            resolution_date=_dt(5),
        )
    )
    ledger.log_forecast(
        ForecastEntry(
            forecast_id="f-2",
            agent_id="macro.agent",
            model_family="claude",
            instrument="CDX_HY",
            target="widening_flag",
            kind="binary",
            probability=0.80,
            issued_at=_dt(2),
            resolution_date=_dt(6),
        )
    )
    ledger.log_forecast(
        ForecastEntry(
            forecast_id="f-3",
            agent_id="macro.agent",
            model_family="claude",
            instrument="CDX_HY",
            target="widening_flag",
            kind="binary",
            abstained=True,
            issued_at=_dt(2),
            resolution_date=_dt(6),
        )
    )
    ledger.log_forecast(
        ForecastEntry(
            forecast_id="f-4",
            agent_id="credit.agent",
            model_family="gpt",
            instrument="ACME_TLB",
            target="spread_bps",
            kind="continuous",
            ensemble=[420.0, 440.0, 460.0],
            issued_at=_dt(1),
            resolution_date=_dt(5),
        )
    )

    # Publish realized observations into bitemporal store
    for field, inst, valid_d, pub_d, val in [
        ("widening_flag", "CDX_HY", _dt(5), _dt(5), Decimal("1")),
        ("widening_flag", "CDX_HY", _dt(6), _dt(7), Decimal("0")),
        ("spread_bps", "ACME_TLB", _dt(5), _dt(5), Decimal("450")),
    ]:
        store.append(
            Observation(
                instrument_id=inst,
                field=field,
                value=val,
                unit="unit",
                kind=ValueKind.OBSERVED,
                times=TimeAxes(
                    valid_time=valid_d,
                    publication_time=pub_d,
                    publication_basis=PublicationBasis.SOURCE,
                    recorded_time=pub_d,
                ),
                source=SourceRef(
                    source_id="feed.test",
                    canonical_uri="https://example.com/feed",
                    artifact_sha256="a" * 64,
                ),
            )
        )

    # At day 6, day-6 observation isn't published until day 7 -> zero lookahead leakage!
    resolved_day6 = ledger.resolve_from_observation_store(store, as_of=_dt(6))
    assert len(resolved_day6) == 2

    # At day 7, remaining forecasts resolve
    resolved_day7 = ledger.resolve_from_observation_store(store, as_of=_dt(7))
    assert len(resolved_day7) == 2

    artifact = ledger.to_studio_artifact(as_of=_dt(8), top_misses=2)
    assert artifact["schema_version"] == "track_record_telemetry.v1"
    assert artifact["resolved_forecasts"] == 4
    assert artifact["open_forecasts"] == 0
    assert artifact["overall"]["binary"]["count"] == 2
    assert artifact["overall"]["binary"]["abstention"]["abstained"] == 1
    assert "spread_bps" in artifact["overall"]["continuous"]
    bin_misses = [m for m in artifact["worst_misses"] if m["kind"] == "binary"]
    assert bin_misses[0]["forecast_id"] == "f-2"

    # Tamper detection on reload
    text = ledger_path.read_text(encoding="utf-8").replace("0.85", "0.15", 1)
    ledger_path.write_text(text, encoding="utf-8")
    tampered = TrackRecordLedger(ledger_path)
    with pytest.raises(StoreIntegrityError):
        tampered.verify()


def test_track_record_concurrent_writers_keep_valid_chain(tmp_path: Path):
    path = tmp_path / "shared.jsonl"
    writer_a = TrackRecordLedger(path)
    writer_a.log_forecast(
        ForecastEntry(
            forecast_id="c-1",
            agent_id="a1",
            model_family="claude",
            instrument="HYG",
            target="flag",
            kind="binary",
            probability=0.6,
            issued_at=_dt(1),
            resolution_date=_dt(2),
        )
    )
    writer_b = TrackRecordLedger(path)
    writer_b.log_forecast(
        ForecastEntry(
            forecast_id="c-2",
            agent_id="a1",
            model_family="claude",
            instrument="HYG",
            target="flag",
            kind="binary",
            probability=0.7,
            issued_at=_dt(1),
            resolution_date=_dt(3),
        )
    )
    # writer_a appends again after writer_b advanced the file head
    writer_a.log_forecast(
        ForecastEntry(
            forecast_id="c-3",
            agent_id="a1",
            model_family="claude",
            instrument="HYG",
            target="flag",
            kind="binary",
            probability=0.8,
            issued_at=_dt(1),
            resolution_date=_dt(4),
        )
    )
    assert TrackRecordLedger(path).verify() == 3


def test_resolve_ignores_forecast_and_synthetic_observations(tmp_path: Path):
    ledger = TrackRecordLedger(tmp_path / "tr.jsonl")
    store = ObservationStore.open(tmp_path / "obs.jsonl")
    ledger.log_forecast(
        ForecastEntry(
            forecast_id="pred-only",
            agent_id="a1",
            model_family="claude",
            instrument="HYG",
            target="spread_bps",
            kind="continuous",
            ensemble=[400.0, 420.0],
            issued_at=_dt(1),
            resolution_date=_dt(5),
        )
    )
    # Only a FORECAST observation exists -> must NOT resolve the forecast
    store.append(
        Observation(
            instrument_id="HYG",
            field="spread_bps",
            value=Decimal("410"),
            unit="bps",
            kind=ValueKind.FORECAST,
            times=TimeAxes(
                valid_time=_dt(5),
                issued_time=_dt(4),
                horizon="P1D",
                recorded_time=_dt(4),
            ),
            source=SourceRef(source_id="model.pred"),
        )
    )
    assert ledger.resolve_from_observation_store(store, as_of=_dt(6)) == []
    assert ledger.score()["open_forecasts"] == 1


def test_verify_rejects_duplicate_forecast_records(tmp_path: Path):
    import json
    from core.provenance.ledger import ProvenanceRecord

    path = tmp_path / "dup.jsonl"
    ev = ForecastEntry(
        forecast_id="dup-1",
        agent_id="a1",
        model_family="claude",
        instrument="HYG",
        target="flag",
        kind="binary",
        probability=0.5,
        issued_at=_dt(1),
        resolution_date=_dt(2),
    ).to_event()
    r1 = ProvenanceRecord(event=ev, previous_hash=None).as_dict()
    r2 = ProvenanceRecord(event=ev, previous_hash=r1["record_hash"]).as_dict()
    path.write_text(json.dumps(r1) + "\n" + json.dumps(r2) + "\n", encoding="utf-8")
    with pytest.raises(StoreIntegrityError, match="duplicate forecast_id"):
        TrackRecordLedger(path).verify()
