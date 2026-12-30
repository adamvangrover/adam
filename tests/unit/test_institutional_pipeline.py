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


def test_stage2_v30_3_multimodel_credit_bridge_stress_and_rollups():
    summary = json.loads((REPO / "data" / "models" / "universe_summary.json").read_text(encoding="utf-8"))
    stress = json.loads((REPO / "data" / "models" / "stress_matrix.json").read_text(encoding="utf-8"))
    disl = json.loads((REPO / "data" / "models" / "dislocations.json").read_text(encoding="utf-8"))
    sectors = json.loads((REPO / "data" / "models" / "sector_analytics.json").read_text(encoding="utf-8"))
    dc = json.loads((REPO / "data" / "models" / "datacenter_monitor.json").read_text(encoding="utf-8"))
    port = json.loads((REPO / "data" / "models" / "portfolio_analytics.json").read_text(encoding="utf-8"))

    assert summary["issuer_count"] >= 120
    assert summary["gics_sector_count"] == 11
    assert summary["layer0_pass_count"] >= 118
    assert summary["layer0_fail_count"] == 0
    buckets = summary["bucket_distribution"]
    for b in ("IG", "BB", "B", "CCC"):
        assert buckets.get(b, 0) >= 8, f"Expected meaningful coverage in credit bucket {b}, got {buckets}"

    assert sectors["sector_count"] == 11
    assert dc["monitored_count"] >= 30
    assert port["issuer_count"] == summary["issuer_count"]
    assert len(stress["scenarios"]) == 5
    assert {s["scenario_id"] for s in stress["scenarios"]} == {
        "BASE", "RATES_PLUS_150", "RECESSION_SHOCK", "REFI_CRUNCH", "SUPPLY_CHAIN_SHOCK"
    }
    assert len(disl["dislocations"]) >= 1

    valid_sectors = {s["sector"] for s in sectors["sectors"]}
    for item in summary["issuers"]:
        tkr = item["ticker"]
        assert item["sector"] in valid_sectors, f"Broken sector foreign key for {tkr}: {item['sector']}"
        model = json.loads((REPO / "data" / "models" / f"{tkr}.model.json").read_text(encoding="utf-8"))
        c = model["credit_calculated"]
        v = model["valuation_calculated"]
        rb = c["rating_bridge"]
        assert v["target_price"] > 0
        assert c["shadow_rating"] in VALID_RATINGS
        assert set(c["models"].keys()) == {"sp_anchor", "altman_z", "merton_structural", "agency_benchmark"}
        for k in ("quant_anchor", "cyclicality_adj", "secular_trend_adj", "policy_lmt_adj", "final_adam_rating", "confidence_band"):
            assert k in rb, f"Missing rating_bridge field {k} on {tkr}"
        assert "business_profile" in model and "strengths" in model["business_profile"]
        assert "target_bridge" in v and "street_consensus" in v
        assert len(model["stress_scenarios"]) == 5
        assert len(model["provenance"]["model_sha256"]) == 64

    lines = [ln for ln in (REPO / "state" / "ratings_targets.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 1
    last = json.loads(lines[-1])
    assert last["record_hash"].startswith("sha256:")
    assert last["event"]["issuer_count"] >= 120


def test_stage3_deliverables_sliders_8slide_decks_and_5stage_ledger():
    summary = json.loads((REPO / "data" / "models" / "universe_summary.json").read_text(encoding="utf-8"))
    out = REPO / "reports" / "coverage"
    assert (out / "index.html").is_file()
    assert (out / "process.html").is_file()
    assert (out / "outlooks" / "macro_credit_outlook.html").is_file()
    assert (out / "outlooks" / "macro_credit_outlook.md").is_file()
    for fn in ("stress_matrix.json", "dislocations.json", "sector_analytics.json", "datacenter_monitor.json", "portfolio_analytics.json"):
        assert (out / "models" / fn).is_file(), f"Missing model rollup export {fn}"

    with (out / "models" / "coverage_universe_models.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == summary["issuer_count"]
    assert {"agency_sp", "merton_dd", "street_target_mean", "dislocation_type", "confidence_band", "is_data_center_ai"}.issubset(rows[0].keys())

    for item in summary["issuers"]:
        tkr = item["ticker"]
        html_rpt = out / "reports" / f"{tkr}_report.html"
        deck_html = out / "presentations" / f"{tkr}_ic_deck.html"
        assert html_rpt.is_file()
        assert (out / "reports" / f"{tkr}_report.md").is_file()
        assert deck_html.is_file()
        assert (out / "models" / f"{tkr}.model.json").is_file()

    sample_rpt = (out / "reports" / "NVDA_report.html").read_text(encoding="utf-8")
    assert 'id="adam-sandbox"' in sample_rpt and "Same-Sector Peer Comparison" in sample_rpt and "Cyclicality" in sample_rpt
    sample_deck = (out / "presentations" / "CYH_ic_deck.html").read_text(encoding="utf-8")
    assert "SLIDE 7 // 5-SCENARIO MACRO" in sample_deck and "1 / 8" in sample_deck

    runs = json.loads((REPO / "data" / "pipeline_runs.json").read_text(encoding="utf-8"))
    assert len(runs["latest"]["stages"]) == 5


def test_stage3b_3c_flagship_desks_analytics_hubs_skins_and_surface_classification():
    for rel in (
        "public/sectors/index.html",
        "public/datacenter/index.html",
        "public/portfolio/index.html",
        "public/fortress-hunt/index.html",
        "public/market-mayhem/index.html",
        "public/daily/index.html",
        "public/guide/index.html",
        "data/daily_briefing.json",
        "data/surface_classification.json",
        "docs/FIELD_GUIDE.md",
        "docs/SURFACE_AUDIT_AND_LIFECYCLE.md",
        "docs/V30_3_UPGRADE_LOG.md",
        "shared/ui/adam_handoff.js",
    ):
        assert (REPO / rel).is_file(), f"Missing v30.3 artifact: {rel}"

    # Verify Three-Cadence editorial badges
    assert "DAILY CADENCE" in (REPO / "public" / "daily" / "index.html").read_text(encoding="utf-8")
    assert "WEEKLY CADENCE" in (REPO / "public" / "market-mayhem" / "index.html").read_text(encoding="utf-8")
    assert "QUARTERLY CADENCE" in (REPO / "public" / "fortress-hunt" / "index.html").read_text(encoding="utf-8")

    # Verify unified 6-skin nav spine
    shell_js = (REPO / "shared" / "ui" / "adam_shell.js").read_text(encoding="utf-8")
    for nav_lbl in ("Coverage (122)", "Sectors", "Data Centers", "Portfolio", "Fortress & Hunt", "Market Mayhem", "ADAM Daily", "Benchmarks", "Workstation", "Guide & FAQ", "Directory", "Catalog", "Handoff ↗"):
        assert nav_lbl in shell_js, f"Unified shell missing nav item: {nav_lbl}"

    cls = json.loads((REPO / "data" / "surface_classification.json").read_text(encoding="utf-8"))
    assert cls["total_html_surfaces"] >= 1000
    assert cls["tier_counts"].get("CANONICAL_v30_2", 0) >= 260
    assert cls["canonical_external_cdn_violations"] == []

    daily = json.loads((REPO / "data" / "daily_briefing.json").read_text(encoding="utf-8"))
    assert daily["issuer_count"] >= 120
    assert daily["cadence"] == "DAILY"
    assert len(daily["top_gainers"]) >= 5 and len(daily["top_decliners"]) >= 5


def test_dc_leases_mw_workstation_122_and_empirical_scorecards():
    # 1. Live SEC EDGAR ASC 842 leases, uncommenced DC commitments & 10-K MW capacity
    dc_fil = json.loads((REPO / "data" / "intel" / "datacenter_filings_latest.json").read_text(encoding="utf-8"))
    assert dc_fil["xbrl_leases_observed"] >= 40
    assert dc_fil["uncommenced_leases_observed"] >= 5
    assert dc_fil["power_capacity_mw_observed"] >= 6

    dc_mon = json.loads((REPO / "data" / "models" / "datacenter_monitor.json").read_text(encoding="utf-8"))
    assert dc_mon["xbrl_leases_observed_count"] >= 35
    assert dc_mon["total_on_bs_leases_usd_b"] >= 200.0
    assert dc_mon["total_uncommenced_leases_usd_b"] >= 200.0
    assert dc_mon["total_disclosed_power_gw"] >= 100.0
    dc_html = (REPO / "public" / "datacenter" / "index.html").read_text(encoding="utf-8")
    assert "OBSERVED_10K_EXCERPT" in dc_html and "Lease-Adj Lev" in dc_html

    # 2. Workstation preloaded shards upgraded to full 122-issuer universe (+ BLTC & SYNTH_TMT_01)
    ws_manifest = json.loads((REPO / "workstation" / "shards" / "manifest.json").read_text(encoding="utf-8"))
    corp_entry = next(s for s in ws_manifest["shards"] if s["shard_id"] == "shard_corporates_credit")
    assert corp_entry["record_count"] >= 122

    # 3. Empirical PDIL 122-issuer calibration & deterministic fixture scorecard
    sc = json.loads((REPO / "evals" / "scorecards" / "pdil_v30_3_empirical.json").read_text(encoding="utf-8"))
    assert sc["epistemic"] == "EMPIRICAL_MEASURED"
    assert sc["coverage_metrics"]["issuers_evaluated"] >= 120
    assert sc["coverage_metrics"]["layer0_pass_rate_pct"] == 100.0
    assert sc["deterministic_fixture_suite"]["pass_rate_pct"] == 100.0
    assert sc["deterministic_fixture_suite"]["registry_policy_audit"]["cross_family_verifier_enforced"] is True
    assert sc["deterministic_fixture_suite"]["registry_policy_audit"]["gpt_6_1_astra_quarantined"] is True
    assert len(sc["scorecard_sha256"]) == 64


