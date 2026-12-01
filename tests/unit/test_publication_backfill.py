import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest
import yaml

from core.publication.backfill import EditionBuilder, ScenarioPath, load_config, load_source
from core.schemas.publication import ESTIMATED_LABEL, Edition

ROOT = Path(__file__).resolve().parents[2]
PUB = ROOT / "showcase" / "data" / "publications"
CHECKED_FAMILIES = ("market_mayhem", "daily_briefing", "market_pulse", "house_view")


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "publications" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scenario_path_is_reproducible_and_pinned():
    bsp = _load_script("build_scenario_path")
    cfg = yaml.safe_load((ROOT / "config/scenarios/2026H2_path.yaml").read_text())
    rebuilt = bsp.build(cfg, "config/scenarios/2026H2_path.yaml")
    committed = json.loads((ROOT / "data/scenarios/2026H2_path.json").read_text())
    assert rebuilt == committed and committed["_estimated"] is True
    path = ScenarioPath(committed)
    for name, spec in cfg["series"].items():
        for d, level in (spec["anchors"] or {}).items():
            assert path.value(name, date.fromisoformat(d)) == pytest.approx(level, abs=10 ** -spec["decimals"])


def test_every_edition_validates_and_is_labelled():
    files = sorted(PUB.glob("*/*.json"))
    assert len(files) > 200
    for f in files:
        edition = Edition.model_validate_json(f.read_text())
        assert edition.estimated and edition.provenance_trace
        assert ESTIMATED_LABEL in f.with_suffix(".md").read_text()


def test_index_points_at_existing_files():
    index = json.loads((PUB / "index.json").read_text())
    for entry in index["editions"]:
        assert (ROOT / entry["json"]).exists() and (ROOT / entry["md"]).exists()
        assert entry["html"] and ESTIMATED_LABEL in (ROOT / entry["html"]).read_text()


def test_backfill_is_deterministic():
    from core.publication.review import review_edition

    cfg = load_config()
    path, source = load_source(cfg, json.loads((PUB / "index.json").read_text())["source"])
    builder, prior = EditionBuilder(path, cfg, source=source), None
    for f in sorted((PUB / "house_view").glob("*.json")):
        stored = json.loads(f.read_text())
        draft = builder.build("house_view", date.fromisoformat(stored["date"]))
        review = stored.pop("review")
        assert draft.to_record() | {"review": {}} == stored | {"review": {}}
        assert review_edition(draft, prior) == review
        prior = draft


def test_manifest_has_no_gap_beyond_twice_cadence_and_reaches_november():
    cfg = load_config()
    lo, hi = cfg["window"]["start"], cfg["window"]["end"]
    pages = json.loads((ROOT / "showcase/manifest.json").read_text())["dashboards"]
    for family in CHECKED_FAMILIES:
        dates = sorted({date.fromisoformat(p["date"]) for p in pages
                        if p["family"] == family and len(p.get("date") or "") == 10 and lo <= p["date"] <= hi})
        gaps = [(b - a).days for a, b in zip(dates, dates[1:])]
        assert max(gaps) <= 2 * cfg["families"][family]["cadence_days"], family
        assert dates[-1].strftime("%Y-%m") == "2026-11", family


def test_price_targets_latest_matches_engine():
    from core.publication.valuation import compute_targets

    latest = json.loads((PUB / "price_targets_latest.json").read_text())
    assert latest["_estimated"] is True and latest["label"] == ESTIMATED_LABEL
    expected = {t.ticker: t for t in compute_targets(latest["risk_free_rate_pct"])}
    assert {t["ticker"] for t in latest["targets"]} == set(expected)
    for t in latest["targets"]:
        e = expected[t["ticker"]]
        assert (t["bear"], t["base"], t["bull"], t["weighted"]) == (e.bear, e.base, e.bull, e.weighted)
        assert (ROOT / t["inputs_ref"]).exists()


def test_coverage_reuses_credit_memo_tickers():
    cov = yaml.safe_load((ROOT / "config/valuation/coverage_2026.yaml").read_text())
    for ticker, spec in cov["coverage"].items():
        assert (ROOT / spec["memo"]).exists() and ticker in spec["memo"]


def test_observed_path_is_hashed_sourced_and_not_estimated():
    bop = _load_script("build_observed_path")
    committed = json.loads((ROOT / "data/observed/2026H2_observed.json").read_text())
    cfg = yaml.safe_load((ROOT / "config/observed/2026H2_observed.yaml").read_text())
    body = {"dates": committed["dates"], "series": committed["series"]}
    trace = committed["provenance_trace"][0]
    assert committed["_estimated"] is False and trace["generator"] == bop.GENERATOR
    assert trace["content_hash"] == bop.hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    assert set(committed["series"]) == set(cfg["series"]) == set(load_config()["snapshot_series"])
    for name, s in committed["series"].items():
        assert len(s["values"]) == len(committed["dates"]) and s["source"]["id"] == cfg["series"][name]["id"]
        assert s["source"]["url"].startswith("https://")


def test_observed_parsers_and_carry_forward():
    bop = _load_script("build_observed_path")
    fred = bop.parse_fred_csv("observation_date,X\n2026-04-01,4.30\n2026-04-02,.\n2026-04-03,4.40\n")
    assert fred == {date(2026, 4, 1): 4.30, date(2026, 4, 3): 4.40}
    # 2026-04-01 00:00 New York (EDT) is 04:00 UTC; the exchange calendar date must win over UTC offsets.
    chart = {"chart": {"result": [{"meta": {"exchangeTimezoneName": "America/New_York"},
                                   "timestamp": [1775016000, 1775102400],
                                   "indicators": {"quote": [{"close": [100.0, None]}]}}]}}
    assert bop.parse_yahoo_chart(chart) == {date(2026, 4, 1): 100.0}
    cfg = {"fetch": {"start": "2026-04-01", "end": "2026-04-03"}, "calendar": "a",
           "providers": {"fred": {"url": "https://x/{id}?{start}&{end}"}},
           "series": {"a": {"provider": "fred", "id": "A", "label": "A", "unit": "", "decimals": 2},
                      "b": {"provider": "fred", "id": "B", "label": "B", "unit": "bp", "decimals": 0, "scale": 100}}}
    out = bop.build(cfg, "cfg.yaml", {"a": {date(2026, 4, 1): 1.0, date(2026, 4, 3): 2.0},
                                       "b": {date(2026, 3, 31): 3.0, date(2026, 4, 3): 3.5}}, "2026-04-04T00:00:00Z")
    assert out["dates"] == ["2026-04-01", "2026-04-03"] and out["_estimated"] is False
    assert out["series"]["b"]["values"] == [300.0, 350.0] and out["series"]["b"]["filled"] == 1
    with pytest.raises(ValueError):
        bop.align(cfg, {"a": {date(2026, 4, 1): 1.0}, "b": {date(2026, 4, 2): 1.0}})


def test_source_selects_labels_and_snapshot_flags():
    cfg = load_config()
    for name, spec in cfg["sources"].items():
        path, source = load_source(cfg, name)
        edition = EditionBuilder(path, cfg, source=source).build("daily_briefing", date(2026, 11, 2))
        assert edition.sources[0].ref == spec["path"] and spec["disclaimer"] in edition.to_record()["sections"][-1]["body"]
        assert all(i.estimated is spec["estimated"] for i in edition.market_snapshot)
        assert edition.estimated and all(c.estimated for c in edition.calls)
