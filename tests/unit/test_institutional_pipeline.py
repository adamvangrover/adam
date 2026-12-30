"""Unit tests for the 60-issuer v2 Institutional Data, Intel, Multi-Model Credit/Valuation, Stress & Deliverables Pipeline."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
VALID_RATINGS = {
    "AAA", "AA+", "AA", "AA-", "A+", "A", "A-",
    "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-",
    "B+", "B", "B-", "CCC+", "CCC", "CCC-",
}


def test_coverage_universe_has_60_issuers_11_macro_series_and_configs():
    cfg = yaml.safe_load((REPO / "config" / "coverage_universe.yaml").read_text(encoding="utf-8"))
    agencies = yaml.safe_load((REPO / "config" / "agency_ratings.yaml").read_text(encoding="utf-8"))
    overlays = yaml.safe_load((REPO / "config" / "qualitative_overlays.yaml").read_text(encoding="utf-8"))

    assert len(cfg["issuers"]) >= 60
    assert len(cfg["macro_series"]) >= 11
    series_ids = {s["id"] for s in cfg["macro_series"]}
    assert "BAMLH0A3HYC" in series_ids, "CCC & Lower OAS series must be configured"

    tickers = [i["ticker"] for i in cfg["issuers"]]
    assert len(tickers) == len(set(tickers)), "Duplicate tickers in coverage_universe.yaml"
    max_n = overlays["bounds"]["max_credit_notches"]
    max_v = overlays["bounds"]["max_valuation_overlay_pct"]
    assert max_n == 2 and max_v == 15.0
    for issuer in cfg["issuers"]:
        tkr = issuer["ticker"]
        assert len(issuer["cik"]) == 10 and issuer["cik"].isdigit()
        assert tkr in agencies["ratings"], f"Missing agency rating for {tkr}"
        ov = overlays["overlays"].get(tkr)
        if ov:
            assert -max_n <= ov["credit_notch_adj"] <= max_n, f"Unbounded credit overlay for {tkr}"
            assert -max_v <= ov["valuation_overlay_pct"] <= max_v, f"Unbounded valuation overlay for {tkr}"


def test_stage1_and_stage1b_observed_snapshots_have_sha256_provenance():
    macro = json.loads((REPO / "data" / "market_snapshots" / "macro_latest.json").read_text(encoding="utf-8"))
    equities = json.loads((REPO / "data" / "market_snapshots" / "equity_latest.json").read_text(encoding="utf-8"))
    fund_manifest = json.loads((REPO / "data" / "fundamentals" / "manifest.json").read_text(encoding="utf-8"))
    consensus = json.loads((REPO / "data" / "intel" / "consensus_latest.json").read_text(encoding="utf-8"))
    events = json.loads((REPO / "data" / "intel" / "events_and_news_latest.json").read_text(encoding="utf-8"))

    assert macro["series_count"] >= 11
    assert macro["series"]["DGS10"]["epistemic"] == "OBSERVED"
    assert macro["series"]["BAMLH0A3HYC"]["epistemic"] == "OBSERVED"
    assert len(macro["series"]["DGS10"]["source_sha256"]) == 64

    assert equities["quote_count"] >= 60
    assert equities["quotes"]["AAPL"]["price"] > 0
    assert equities["quotes"]["AAPL"]["vol_1y_ann"] is not None
    assert fund_manifest["observed_count"] >= 60
    assert consensus["observed_count"] >= 50
    assert events["issuer_count"] >= 60


def test_stage2_v2_multimodel_credit_valuation_stress_and_dislocations():
    summary = json.loads((REPO / "data" / "models" / "universe_summary.json").read_text(encoding="utf-8"))
    stress = json.loads((REPO / "data" / "models" / "stress_matrix.json").read_text(encoding="utf-8"))
    disl = json.loads((REPO / "data" / "models" / "dislocations.json").read_text(encoding="utf-8"))

    assert summary["issuer_count"] >= 60
    assert summary["layer0_pass_count"] >= 58
    assert summary["layer0_fail_count"] == 0
    buckets = summary["bucket_distribution"]
    for b in ("IG", "BB", "B", "CCC"):
        assert buckets.get(b, 0) >= 4, f"Expected meaningful coverage in credit bucket {b}, got {buckets}"

    assert len(stress["scenarios"]) == 4
    assert {s["scenario_id"] for s in stress["scenarios"]} == {"BASE", "RATES_PLUS_150", "RECESSION_SHOCK", "REFI_CRUNCH"}
    assert len(disl["dislocations"]) >= 1

    for item in summary["issuers"]:
        tkr = item["ticker"]
        model = json.loads((REPO / "data" / "models" / f"{tkr}.model.json").read_text(encoding="utf-8"))
        c = model["credit_calculated"]
        v = model["valuation_calculated"]
        assert v["target_price"] > 0
        assert c["shadow_rating"] in VALID_RATINGS
        assert set(c["models"].keys()) == {"sp_anchor", "altman_z", "merton_structural", "agency_benchmark"}
        assert "rating_bridge" in c and "target_bridge" in v and "street_consensus" in v
        assert len(model["stress_scenarios"]) == 4
        assert len(model["provenance"]["model_sha256"]) == 64

    # Verify hash-chained append-only ratings ledger
    lines = [ln for ln in (REPO / "state" / "ratings_targets.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 1
    last = json.loads(lines[-1])
    assert last["record_hash"].startswith("sha256:")
    assert last["event"]["issuer_count"] >= 60


def test_stage3_deliverables_sliders_8slide_decks_and_5stage_ledger():
    summary = json.loads((REPO / "data" / "models" / "universe_summary.json").read_text(encoding="utf-8"))
    out = REPO / "reports" / "coverage"
    assert (out / "index.html").is_file()
    assert (out / "process.html").is_file()
    assert (out / "outlooks" / "macro_credit_outlook.html").is_file()
    assert (out / "outlooks" / "macro_credit_outlook.md").is_file()
    assert (out / "models" / "stress_matrix.json").is_file()
    assert (out / "models" / "dislocations.json").is_file()

    with (out / "models" / "coverage_universe_models.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == summary["issuer_count"]
    assert {"agency_sp", "merton_dd", "street_target_mean", "dislocation_type"}.issubset(rows[0].keys())

    for item in summary["issuers"]:
        tkr = item["ticker"]
        html_rpt = out / "reports" / f"{tkr}_report.html"
        deck_html = out / "presentations" / f"{tkr}_ic_deck.html"
        assert html_rpt.is_file()
        assert (out / "reports" / f"{tkr}_report.md").is_file()
        assert deck_html.is_file()
        assert (out / "models" / f"{tkr}.model.json").is_file()

    sample_rpt = (out / "reports" / "AAPL_report.html").read_text(encoding="utf-8")
    assert 'id="adam-sandbox"' in sample_rpt and 'id="sl-wacc"' in sample_rpt
    sample_deck = (out / "presentations" / "CYH_ic_deck.html").read_text(encoding="utf-8")
    assert "SLIDE 7 // 4-SCENARIO MACRO" in sample_deck and "1 / 8" in sample_deck

    runs = json.loads((REPO / "data" / "pipeline_runs.json").read_text(encoding="utf-8"))
    assert len(runs["latest"]["stages"]) == 5


def test_stage3b_flagship_desks_handoff_and_surface_classification():
    for rel in (
        "public/fortress-hunt/index.html",
        "public/market-mayhem/index.html",
        "public/daily/index.html",
        "public/guide/index.html",
        "data/daily_briefing.json",
        "data/surface_classification.json",
        "docs/FIELD_GUIDE.md",
        "docs/SURFACE_AUDIT_AND_LIFECYCLE.md",
        "shared/ui/adam_handoff.js",
    ):
        assert (REPO / rel).is_file(), f"Missing v30.2 artifact: {rel}"

    shell_js = (REPO / "shared" / "ui" / "adam_shell.js").read_text(encoding="utf-8")
    for nav_lbl in ("Coverage (60)", "Fortress & Hunt", "Market Mayhem", "ADAM Daily", "Workstation", "Guide & FAQ", "Directory", "Catalog", "Handoff ↗"):
        assert nav_lbl in shell_js, f"Unified shell missing nav item: {nav_lbl}"

    cls = json.loads((REPO / "data" / "surface_classification.json").read_text(encoding="utf-8"))
    assert cls["total_html_surfaces"] >= 1000
    assert cls["tier_counts"].get("CANONICAL_v30_2", 0) >= 140
    assert cls["canonical_external_cdn_violations"] == []

    daily = json.loads((REPO / "data" / "daily_briefing.json").read_text(encoding="utf-8"))
    assert daily["issuer_count"] >= 60
    assert len(daily["top_gainers"]) >= 5 and len(daily["top_decliners"]) >= 5

