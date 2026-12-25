"""Tests for scripts/score_track_record.py and Studio track_record_telemetry.v1 rendering."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from scripts.score_track_record import FAIL, HOLD, PASS, run_cli
from src.adam.core.observation import (
    Observation,
    PublicationBasis,
    SourceRef,
    TimeAxes,
    ValueKind,
)
from src.adam.core.observation_store import ObservationStore
from src.adam.core.track_record import ForecastEntry, OutcomeEntry, TrackRecordLedger


def _dt(day: int) -> datetime:
    return datetime(2026, 2, day, 12, 0, tzinfo=timezone.utc)


def test_score_track_record_cli_emits_studio_artifact(tmp_path: Path):
    ledger_path = tmp_path / "track_record.jsonl"
    obs_path = tmp_path / "obs.jsonl"
    out_path = tmp_path / "track_record.json"

    ledger = TrackRecordLedger(ledger_path)
    ledger.log_forecast(
        ForecastEntry(
            forecast_id="cli-1",
            agent_id="macro.v1",
            model_family="claude",
            instrument="HYG",
            target="default_spike",
            kind="binary",
            probability=0.75,
            issued_at=_dt(1),
            resolution_date=_dt(5),
        )
    )
    store = ObservationStore.open(obs_path)
    store.append(
        Observation(
            instrument_id="HYG",
            field="default_spike",
            value=Decimal("1"),
            unit="flag",
            kind=ValueKind.OBSERVED,
            times=TimeAxes(
                valid_time=_dt(5),
                publication_time=_dt(5),
                publication_basis=PublicationBasis.SOURCE,
                recorded_time=_dt(5),
            ),
            source=SourceRef(
                source_id="feed.cli",
                canonical_uri="https://example.com/hyg",
                artifact_sha256="b" * 64,
            ),
        )
    )

    rc = run_cli([
        "--ledger", str(ledger_path),
        "--observations", str(obs_path),
        "--as-of", "2026-02-06T00:00:00Z",
        "--out", str(out_path),
    ])
    assert rc == PASS
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "track_record_telemetry.v1"
    assert data["newly_resolved_in_run"] == 1
    assert data["resolved_forecasts"] == 1
    assert data["overall"]["binary"]["mean_brier"] == 0.0625


def test_studio_js_supports_track_record_schema():
    root = Path(__file__).resolve().parents[2]
    app_js = (root / "apps" / "studio" / "src" / "app.js").read_text(encoding="utf-8")
    index_html = (root / "apps" / "studio" / "src" / "index.html").read_text(encoding="utf-8")
    assert "track_record_telemetry.v1" in app_js
    assert "renderTrackRecord" in app_js
    assert 'id="track-record"' in index_html


def test_score_cli_refuses_to_overwrite_ledger(tmp_path: Path):
    ledger_path = tmp_path / "track_record.jsonl"
    ledger_path.write_text("", encoding="utf-8")
    rc = run_cli(["--ledger", str(ledger_path), "--out", str(ledger_path)])
    assert rc == FAIL
    assert ledger_path.read_text(encoding="utf-8") == ""


def test_score_cli_holds_on_continuous_drift(tmp_path: Path):
    ledger_path = tmp_path / "cont.jsonl"
    ledger = TrackRecordLedger(ledger_path)
    # 6 tight forecasts followed by 6 large misses -> triggers continuous Page-Hinkley drift
    for idx in range(12):
        fid = f"cont-{idx}"
        ledger.log_forecast(
            ForecastEntry(
                forecast_id=fid,
                agent_id="credit.v1",
                model_family="gpt",
                instrument="ACME_TLB",
                target="spread_bps",
                kind="continuous",
                ensemble=[100.0, 100.5],
                issued_at=_dt(1),
                resolution_date=_dt(2 + idx),
            )
        )
        realized = 100.2 if idx < 6 else 180.0
        ledger.log_outcome(
            OutcomeEntry(forecast_id=fid, realized_value=realized, resolved_at=_dt(2 + idx))
        )
    rc = run_cli(["--ledger", str(ledger_path), "--as-of", "2026-02-20T00:00:00Z", "--fail-on-drift"])
    assert rc == HOLD


def test_score_cli_does_not_false_alarm_on_mixed_continuous_units(tmp_path: Path):
    ledger_path = tmp_path / "mixed.jsonl"
    ledger = TrackRecordLedger(ledger_path)
    # 4 yield_pct forecasts (tiny scale ~0.05 error) followed by 4 spread_bps (larger scale ~5.0 error)
    for idx in range(4):
        fid = f"y-{idx}"
        ledger.log_forecast(
            ForecastEntry(
                forecast_id=fid,
                agent_id="macro.v1",
                model_family="claude",
                instrument="fred:DGS10",
                target="yield_pct",
                kind="continuous",
                ensemble=[4.0, 4.1],
                issued_at=_dt(1),
                resolution_date=_dt(2 + idx),
            )
        )
        ledger.log_outcome(OutcomeEntry(forecast_id=fid, realized_value=4.05, resolved_at=_dt(2 + idx)))
    for idx in range(4):
        fid = f"s-{idx}"
        ledger.log_forecast(
            ForecastEntry(
                forecast_id=fid,
                agent_id="macro.v1",
                model_family="claude",
                instrument="ACME_TLB",
                target="spread_bps",
                kind="continuous",
                ensemble=[400.0, 410.0],
                issued_at=_dt(1),
                resolution_date=_dt(6 + idx),
            )
        )
        ledger.log_outcome(OutcomeEntry(forecast_id=fid, realized_value=405.0, resolved_at=_dt(6 + idx)))
    rc = run_cli(["--ledger", str(ledger_path), "--as-of", "2026-02-20T00:00:00Z", "--fail-on-drift"])
    assert rc == PASS
