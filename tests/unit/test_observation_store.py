"""ObservationStore: append-only hash chain, idempotent re-ingestion, corrections, dual-axis as_of (both backends)."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from src.adam.core.adapters.observation_snapshots import from_observed_snapshot
from src.adam.core.observation import EpistemicClass, Observation, SourceRef, TimeAxes
from src.adam.core.observation_store import ObservationStore, StoreIntegrityError

T0 = datetime(2026, 11, 25, 21, tzinfo=timezone.utc)
DAY = timedelta(days=1)
SHA = "b" * 64
ROOT = Path(__file__).resolve().parents[2]


def _obs(value="4.12", valid=T0, published=T0 + timedelta(hours=1), basis="source", recorded=None, **kw):
    recorded = recorded or (published or valid) + timedelta(hours=1)
    times = {"valid_time": valid, "publication_time": published, "publication_basis": basis if published else None,
             "retrieval_time": recorded, "recorded_time": recorded, **kw.pop("times", {})}
    source = {"source_id": "fred:DGS10", "canonical_uri": "https://fred.stlouisfed.org/series/DGS10",
              "artifact_sha256": SHA, **kw.pop("source", {})}
    return Observation(instrument_id="fred:DGS10", field="close", kind=kw.pop("kind", "observed"), unit="pct",
                       value=Decimal(value), times=TimeAxes(**times), source=SourceRef(**source), **kw)


@pytest.fixture(params=["memory", "jsonl", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        return ObservationStore()
    return ObservationStore.open(tmp_path / ("obs.jsonl" if request.param == "jsonl" else "obs.sqlite"))


def _reopen(store):
    return ObservationStore(store.backend)


def test_append_is_idempotent_and_survives_reopen(store):
    assert store.append(_obs()) is True
    assert store.append(_obs(recorded=T0 + 9 * DAY)) is False  # same value re-fetched later: same id
    assert store.extend([_obs("4.13", valid=T0 + DAY), _obs()]) == 1
    assert len(store) == 2 and store.verify() == []
    if getattr(store.backend, "path", None):
        again = _reopen(store)
        assert [o.observation_id for o in again] == [o.observation_id for o in store]
        assert again.head == store.head


def test_publication_axis_never_leaks_the_future(store):
    store.append(_obs("4.10", valid=T0 - DAY, published=T0 - DAY + timedelta(hours=1)))
    store.append(_obs("4.12"))
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0).value == Decimal("4.10")
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0 + timedelta(hours=1)).value == Decimal("4.12")
    assert store.as_of("fred:DGS10", "close", T0 - 2 * DAY, known_at=T0 + DAY) is None


def test_system_axis_uses_recorded_time(store):
    store.append(_obs(published=T0 + timedelta(hours=1), recorded=T0 + 5 * DAY))
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0 + DAY) is not None
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0 + DAY, axis="system") is None
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0 + 5 * DAY, axis="system") is not None


def test_inferred_and_unpublished_rows_are_hidden_from_backtests(store):
    store.append(_obs(basis="inferred"))
    store.append(_obs("4.2", valid=T0 + DAY, published=None))
    late = T0 + 30 * DAY
    assert store.series("fred:DGS10", "close", known_at=late) == []
    assert len(store.series("fred:DGS10", "close", known_at=late, allow_inferred=True)) == 1
    assert len(store.series("fred:DGS10", "close", known_at=late, axis="system")) == 2


def test_later_vintage_wins_only_once_known(store):
    store.append(_obs("3.0", source={"source_id": "alfred:GDP"}, times={"vintage": "2026-10-30"}))
    store.append(_obs("3.4", published=T0 + 30 * DAY, source={"source_id": "alfred:GDP"},
                      times={"vintage": "2026-11-26"}))
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0 + DAY).value == Decimal("3.0")
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0 + 31 * DAY).value == Decimal("3.4")
    assert len(store.history("fred:DGS10", "close")) == 2


def test_corrections_and_retractions(store):
    original = _obs("4.12")
    store.append(original)
    fixed = _obs("4.21", published=T0 + 3 * DAY, supersedes=original.observation_id)
    store.append(fixed)
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0 + DAY).value == Decimal("4.12")
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0 + 4 * DAY).value == Decimal("4.21")
    retract = _obs("4.21", published=T0 + 5 * DAY, supersedes=fixed.observation_id,
                   claimed_epistemic_class=EpistemicClass.REJECTED, source={"source_id": "fred:DGS10#retract"})
    store.append(_obs("4.0", valid=T0 - DAY, published=T0 - DAY))
    store.append(retract)  # a rejected correction retracts the value; the prior day shows through
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0 + 6 * DAY).value == Decimal("4.0")
    assert len(store.history("fred:DGS10", "close")) == 4
    with pytest.raises(StoreIntegrityError, match="unknown"):
        store.append(_obs("1", supersedes="obs-" + "0" * 64))


def test_same_source_can_retract_an_unchanged_value(store):
    original = _obs()
    store.append(original)
    retract = _obs(published=T0 + 2 * DAY, supersedes=original.observation_id,
                   claimed_epistemic_class=EpistemicClass.REJECTED)
    assert retract.observation_id != original.observation_id
    assert store.append(retract) is True
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0 + DAY) == original
    assert store.as_of("fred:DGS10", "close", T0, known_at=T0 + 3 * DAY) is None


def test_correction_must_stay_on_its_series(store):
    original = _obs()
    store.append(original)
    other = Observation(**{**_obs("5").model_dump(exclude={"observation_id", "epistemic_class"}),
                           "field": "open", "supersedes": original.observation_id})
    with pytest.raises(StoreIntegrityError, match="instrument_id and field"):
        store.append(other)


def test_kind_filter_and_naive_times(store):
    store.append(_obs())
    store.append(_obs("4.5", kind="synthetic"))
    assert {o.kind.value for o in store.visible("fred:DGS10", "close", T0 + DAY)} == {"observed", "synthetic"}
    assert store.as_of("fred:DGS10", "close", T0, T0 + DAY, kinds=["observed"]).value == Decimal("4.12")
    with pytest.raises(ValueError, match="timezone-aware"):
        store.as_of("fred:DGS10", "close", T0.replace(tzinfo=None), T0 + DAY)
    with pytest.raises(ValueError, match="axis"):
        store.as_of("fred:DGS10", "close", T0, T0 + DAY, axis="bogus")


def test_forecasts_are_known_from_issue_time(store):
    fc = Observation(instrument_id="fred:DGS10", field="close", kind="forecast", unit="pct",
                     quantiles={"0.1": "3.9", "0.5": "4.1", "0.9": "4.3"},
                     times=TimeAxes(valid_time=T0 + 5 * DAY, issued_time=T0, horizon="5d", recorded_time=T0),
                     source=SourceRef(source_id="model:rw"))
    store.append(fc)
    assert store.as_of("fred:DGS10", "close", T0 + 5 * DAY, known_at=T0 - DAY) is None
    assert store.as_of("fred:DGS10", "close", T0 + 5 * DAY, known_at=T0).quantiles == fc.quantiles


def test_jsonl_tampering_is_detected(tmp_path):
    path = tmp_path / "obs.jsonl"
    store = ObservationStore.open(path)
    store.extend([_obs("4.1"), _obs("4.2", valid=T0 + DAY), _obs("4.3", valid=T0 + 2 * DAY)])
    lines = path.read_text().splitlines()
    edited = json.loads(lines[1])
    edited["event"]["observation"]["value"] = "9.99"
    path.write_text("\n".join([lines[0], json.dumps(edited), lines[2]]) + "\n")
    assert store.verify() == ["row 1: hash chain broken"]
    with pytest.raises(StoreIntegrityError):
        ObservationStore.open(path)
    path.write_text(lines[0] + "\n")  # truncation leaves a valid but shorter chain
    assert "lost or replaced" in store.verify()[0]


def test_jsonl_append_after_unterminated_last_line(tmp_path):
    path = tmp_path / "obs.jsonl"
    ObservationStore.open(path).append(_obs("4.1"))
    path.write_text(path.read_text().rstrip("\n"))
    assert ObservationStore.open(path).append(_obs("4.2", valid=T0 + DAY)) is True
    again = ObservationStore.open(path)
    assert len(again) == 2 and again.verify() == []


@pytest.mark.parametrize("garbage", ["{not json", "5", '{"event": 1}'])
def test_unreadable_jsonl_records_are_reported(tmp_path, garbage):
    path = tmp_path / "obs.jsonl"
    store = ObservationStore.open(path)
    store.extend([_obs("4.1"), _obs("4.2", valid=T0 + DAY)])
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], garbage]) + "\n")
    assert store.verify() == ["line 2: " + ("unreadable record" if garbage.startswith("{n") else "not a ledger record")]
    with pytest.raises(StoreIntegrityError, match="line 2"):
        ObservationStore.open(path)


def test_sqlite_tampering_is_detected(tmp_path):
    path = tmp_path / "obs.sqlite"
    store = ObservationStore.open(path)
    store.extend([_obs("4.1"), _obs("4.2", valid=T0 + DAY)])
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM observations WHERE seq = 0")
    assert store.verify() == ["row 0: hash chain broken"]
    with sqlite3.connect(path) as db:
        db.execute("UPDATE observations SET record = '{oops' WHERE seq = 1")
    assert store.verify() == ["seq 1: unreadable record"]


def test_open_rejects_unknown_suffix(tmp_path):
    with pytest.raises(ValueError, match="jsonl"):
        ObservationStore.open(tmp_path / "obs.csv")


def test_observed_snapshot_round_trips(tmp_path):
    rows = from_observed_snapshot(ROOT / "data/observed/2026H2_observed.json")
    store = ObservationStore.open(tmp_path / "observed.jsonl")
    assert store.extend(rows) == len(rows)
    assert store.extend(rows) == 0
    again = ObservationStore.open(tmp_path / "observed.jsonl")
    assert again.verify() == [] and len(again) == len(rows)
    spx = rows[0]
    fetched = spx.times.publication_time
    assert again.series(spx.instrument_id, spx.field, known_at=fetched - timedelta(seconds=1)) == []
    assert len(again.series(spx.instrument_id, spx.field, known_at=fetched)) == \
        sum((o.instrument_id, o.field) == (spx.instrument_id, spx.field) for o in rows)
