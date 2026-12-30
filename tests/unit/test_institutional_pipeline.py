"""Unit tests for the 36-issuer Stage 1-4 Institutional Data, Models, Deliverables & Pages Pipeline."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def test_coverage_universe_has_36_issuers_and_10_macro_series():
    cfg = yaml.safe_load((REPO / "config" / "coverage_universe.yaml").read_text(encoding="utf-8"))
    assert len(cfg["issuers"]) >= 36
    assert len(cfg["macro_series"]) >= 10
    tickers = [i["ticker"] for i in cfg["issuers"]]
    assert len(tickers) == len(set(tickers)), "Duplicate tickers in coverage_universe.yaml"
    for issuer in cfg["issuers"]:
        assert len(issuer["cik"]) == 10 and issuer["cik"].isdigit()


def test_stage1_observed_snapshots_have_sha256_provenance():
    macro = json.loads((REPO / "data" / "market_snapshots" / "macro_latest.json").read_text(encoding="utf-8"))
    equities = json.loads((REPO / "data" / "market_snapshots" / "equity_latest.json").read_text(encoding="utf-8"))
    fund_manifest = json.loads((REPO / "data" / "fundamentals" / "manifest.json").read_text(encoding="utf-8"))

    assert macro["series_count"] >= 10
    assert macro["series"]["DGS10"]["epistemic"] == "OBSERVED"
    assert len(macro["series"]["DGS10"]["source_sha256"]) == 64

    assert equities["quote_count"] >= 36
    assert equities["quotes"]["AAPL"]["price"] > 0
    assert fund_manifest["observed_count"] >= 36


def test_stage2_models_and_ratings_ledger_pass_layer0():
    summary = json.loads((REPO / "data" / "models" / "universe_summary.json").read_text(encoding="utf-8"))
    assert summary["issuer_count"] >= 36
    assert summary["layer0_pass_count"] >= 34
    assert summary["layer0_fail_count"] == 0

    for item in summary["issuers"]:
        tkr = item["ticker"]
        model = json.loads((REPO / "data" / "models" / f"{tkr}.model.json").read_text(encoding="utf-8"))
        assert model["valuation_calculated"]["target_price"] > 0
        assert model["credit_calculated"]["shadow_rating"] in {
            "AAA", "AA", "A+", "A", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-", "B+", "B", "CCC+"
        }
        assert len(model["provenance"]["model_sha256"]) == 64

    # Verify hash-chained append-only ratings ledger
    lines = [ln for ln in (REPO / "state" / "ratings_targets.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 1
    last = json.loads(lines[-1])
    assert last["record_hash"].startswith("sha256:")
    assert last["event"]["issuer_count"] >= 36


def test_stage3_deliverables_exist_for_every_issuer():
    summary = json.loads((REPO / "data" / "models" / "universe_summary.json").read_text(encoding="utf-8"))
    out = REPO / "reports" / "coverage"
    assert (out / "index.html").is_file()
    assert (out / "process.html").is_file()
    assert (out / "outlooks" / "macro_credit_outlook.html").is_file()
    assert (out / "outlooks" / "macro_credit_outlook.md").is_file()

    with (out / "models" / "coverage_universe_models.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == summary["issuer_count"]

    for item in summary["issuers"]:
        tkr = item["ticker"]
        assert (out / "reports" / f"{tkr}_report.html").is_file()
        assert (out / "reports" / f"{tkr}_report.md").is_file()
        assert (out / "presentations" / f"{tkr}_ic_deck.html").is_file()
        assert (out / "models" / f"{tkr}.model.json").is_file()

    runs = json.loads((REPO / "data" / "pipeline_runs.json").read_text(encoding="utf-8"))
    assert len(runs["latest"]["stages"]) == 4
