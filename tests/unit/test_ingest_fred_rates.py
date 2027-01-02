from datetime import date, datetime, timezone
from urllib.error import HTTPError

import pytest
import yaml

from scripts import ingest_fred_rates as job
from src.adam.core.observation_store import ObservationStore
from src.adam.core.tools import evidence

CFG = yaml.safe_load(job.CONFIG.read_text())
NOW = datetime(2026, 12, 21, 23, 30, tzinfo=timezone.utc)
ROWS = {"SOFR": {"2026-12-18": "4.18"}, "DGS10": {"2026-12-18": "4.98", "2026-12-21": "5.02", "2026-12-25": "."},
        "BAMLH0A0HYM2": {"2026-12-17": "3.71", "2026-12-18": "3.71"}}


def _csv(rows):
    def fetcher(url):
        series = url.split("id=")[1].split("&")[0]
        return f"observation_date,{series}\n" + "\n".join(f"{d},{v}" for d, v in rows[series].items())
    return fetcher


def _table(rows, status=403):
    def fetcher(url):
        if "fredgraph" in url:
            raise HTTPError(url, status, "Forbidden", {}, None)
        return "".join(f'<tr>\n<th scope="row" class="pe-5">{d}</th>\n<td class="pe-5">{v}</td></tr>'
                       for d, v in rows[url.rsplit("/", 1)[1]].items())
    return fetcher


def _values(store, name, known_at):
    return [str(o.value) for o in ObservationStore.open(store).series(name, f"{name}.close", known_at)]


def test_a_revision_is_a_new_row_and_the_old_value_stays_traceable(tmp_path):
    store = tmp_path / "state" / "observations.jsonl"
    store.parent.mkdir()
    assert len(job.ingest(store, CFG, NOW, fetcher=_csv(ROWS))) == 5
    before = store.read_text()
    assert job.ingest(store, CFG, NOW, fetcher=_csv(ROWS)) == []

    revised = {**ROWS, "BAMLH0A0HYM2": {"2026-12-17": "3.71", "2026-12-18": "3.65"}}
    later = datetime(2026, 12, 22, 23, 30, tzinfo=timezone.utc)
    assert job.ingest(store, CFG, later, fetcher=_csv(revised)) == [
        {"series": "BAMLH0A0HYM2", "date": "2026-12-18", "value": "3.65", "replaces": "3.71"}]
    assert store.read_text().startswith(before) and ObservationStore.open(store).verify() == []
    assert _values(store, "US_HY_OAS", NOW) == ["3.71", "3.71"]
    assert _values(store, "US_HY_OAS", later) == ["3.71", "3.65"]
    usable = [r["record"]["value"] for r in evidence.lookup("US_HY_OAS", root=tmp_path)["records"] if r["usable"]]
    assert usable == ["3.71", "3.65"]
    old = ObservationStore.open(store).history("US_HY_OAS", "US_HY_OAS.close")[1]
    assert evidence.lookup(old.observation_id, root=tmp_path)["status"] == "NOT_USABLE"

    back = datetime(2026, 12, 23, 23, 30, tzinfo=timezone.utc)
    assert len(job.ingest(store, CFG, back, fetcher=_csv(ROWS))) == 1
    assert _values(store, "US_HY_OAS", back) == ["3.71", "3.71"]


def test_blocked_csv_falls_back_to_the_data_table_without_duplicates(tmp_path):
    store = tmp_path / "observations.jsonl"
    assert len(job.ingest(store, CFG, NOW, fetcher=_table(ROWS))) == 5
    uris = {o.source.canonical_uri for o in ObservationStore.open(store).history("US_HY_OAS", "US_HY_OAS.close")}
    assert uris == {"https://fred.stlouisfed.org/data/BAMLH0A0HYM2"}
    assert job.ingest(store, CFG, NOW, fetcher=_csv(ROWS)) == []


def test_csv_timeout_falls_back_to_table_and_all_timeouts_write_nothing(tmp_path):
    store = tmp_path / "observations.jsonl"

    def timeout_then_table(url):
        if "fredgraph" in url:
            raise TimeoutError("FRED request timed out")
        series = url.rsplit("/", 1)[1]
        return "".join(
            f'<tr><th scope="row">{day}</th><td>{value}</td></tr>'
            for day, value in ROWS[series].items()
        )

    assert len(job.ingest(store, CFG, NOW, fetcher=timeout_then_table)) == 5

    untouched = tmp_path / "untouched.jsonl"

    def always_timeout(_url):
        raise TimeoutError("FRED request timed out")

    with pytest.raises(ValueError, match="SOFR: csv: FRED request timed out; table: FRED request timed out"):
        job.ingest(untouched, CFG, NOW, fetcher=always_timeout)
    assert not untouched.exists()


def test_nothing_is_written_if_one_series_fails_or_on_a_dry_run(tmp_path):
    store = tmp_path / "observations.jsonl"
    with pytest.raises(ValueError, match="SOFR: csv: no values.*table: no values"):
        job.ingest(store, CFG, NOW, fetcher=lambda url: "<html>Access Denied</html>")
    job.ingest(store, CFG, NOW, fetcher=_csv(ROWS), dry_run=True)
    assert not store.exists()


def test_a_value_dated_today_waits_for_the_close(tmp_path):
    morning = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
    changes = job.ingest(tmp_path / "o.jsonl", CFG, morning, start=date(2026, 12, 18), fetcher=_csv(ROWS))
    assert "2026-12-21" not in {c["date"] for c in changes}
