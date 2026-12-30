#!/usr/bin/env python3
"""Stage 2 Orchestrator: Cross-Source Reconciliation, 4 Credit Models, 5 Valuation Methods, 4 Stress Scenarios & Dislocations.

    python3 scripts/pipeline/run_models.py [--tickers AAPL,NVDA,CHTR,LUMN]

Outputs:
  - data/models/<TICKER>.model.json
  - data/models/universe_summary.json
  - data/models/stress_matrix.json
  - data/models/dislocations.json
  - state/ratings_targets.jsonl (append-only hash-chained)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from analytics_rollups import build_issuer_business_profile, emit_v303_analytics_rollups  # noqa: E402
from credit_models import (  # noqa: E402
    LADDER_IDX,
    arbitrate_credit_models,
    compute_altman_z_double_prime,
    compute_merton_structural,
    compute_sp_anchor,
)
from src.adam.core.tools.covenants import covenant_headroom  # noqa: E402
from valuation_models import compute_valuation, run_macro_stress_scenarios  # noqa: E402

UNIVERSE_CFG = REPO_ROOT / "config" / "coverage_universe.yaml"
AGENCY_CFG = REPO_ROOT / "config" / "agency_ratings.yaml"
OVERLAY_CFG = REPO_ROOT / "config" / "qualitative_overlays.yaml"
TAXONOMY_CFG = REPO_ROOT / "config" / "sector_taxonomy.yaml"
FUNDAMENTALS_DIR = REPO_ROOT / "data" / "fundamentals"
SNAPSHOTS_DIR = REPO_ROOT / "data" / "market_snapshots"
INTEL_DIR = REPO_ROOT / "data" / "intel"
MODELS_DIR = REPO_ROOT / "data" / "models"
RATINGS_LEDGER = REPO_ROOT / "state" / "ratings_targets.jsonl"


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _as_num(val: Any) -> float | None:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, dict) and isinstance(val.get("raw"), (int, float)):
        return float(val["raw"])
    return None


def _clean_consensus(cons: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.get("raw") if isinstance(v, dict) else v) for k, v in cons.items()}


def _reconcile_financials(
    issuer: dict[str, Any], fund: dict[str, Any], cons: dict[str, Any]
) -> tuple[dict[str, float], dict[str, Any]]:
    """Cross-source reconciliation gate: SEC EDGAR XBRL vs Yahoo financialData."""
    u = fund.get("usd_millions", {})
    ed_rev = float(u.get("revenue", 0.0))
    ed_ebitda = float(u.get("ebitda", 0.0))
    ed_debt = float(u.get("total_debt", 0.0))
    ed_cash = float(u.get("cash_and_st_investments", 0.0))
    ed_fcf = float(u.get("fcf", 0.0))
    ed_shares = float(fund.get("shares_millions", 0.0))

    yh_rev = cons.get("revenue_yahoo_m")
    yh_ebitda = cons.get("ebitda_yahoo_m")
    yh_debt = cons.get("total_debt_yahoo_m")
    yh_cash = cons.get("total_cash_yahoo_m")
    yh_fcf = cons.get("fcf_yahoo_m")
    yh_shares = cons.get("shares_outstanding_m")

    notes: list[str] = []
    status = "RECONCILED"

    # 1. Debt reconciliation (fix missing consolidated XBRL tags & captive finance subsidiaries)
    debt = ed_debt
    if yh_debt is not None and yh_debt > 0:
        if ed_debt <= 0 or abs(ed_debt - yh_debt) / max(1.0, yh_debt) > 0.35:
            debt = float(yh_debt)
            status = "CONTESTED_RECONCILED"
            notes.append(f"Debt reconciled to Yahoo consolidated (${yh_debt:,.0f}M vs EDGAR ${ed_debt:,.0f}M).")
    if issuer.get("has_captive_finance") and debt > 0:
        # Separate industrial debt (~28% of consolidated captive-finance balance sheet) for industrial leverage
        ind_debt = round(debt * 0.28, 2)
        notes.append(f"Captive-finance adjustment applied: industrial debt proxy ${ind_debt:,.0f}M (28% of consolidated ${debt:,.0f}M).")
        debt = ind_debt
        status = "RECONCILED_CAPTIVE_FINANCE"

    # 2. Cash reconciliation
    cash = ed_cash
    if yh_cash is not None and yh_cash > 0 and (ed_cash <= 0 or abs(ed_cash - yh_cash) / max(1.0, yh_cash) > 0.50):
        cash = float(yh_cash)
        notes.append(f"Cash reconciled to Yahoo TTM (${yh_cash:,.0f}M vs EDGAR ${ed_cash:,.0f}M).")

    # 3. EBITDA & Revenue TTM reconciliation
    ebitda = ed_ebitda
    if yh_ebitda is not None and (ed_ebitda <= 0 or abs(ed_ebitda - yh_ebitda) / max(1.0, abs(yh_ebitda)) > 0.35):
        ebitda = float(yh_ebitda)
        status = "CONTESTED_RECONCILED" if status == "RECONCILED" else status
        notes.append(f"EBITDA reconciled to TTM (${yh_ebitda:,.0f}M vs FY10-K ${ed_ebitda:,.0f}M).")

    rev = ed_rev
    if yh_rev is not None and yh_rev > 0 and (ed_rev <= 0 or abs(ed_rev - yh_rev) / max(1.0, yh_rev) > 0.30):
        rev = float(yh_rev)
        notes.append(f"Revenue updated to TTM (${yh_rev:,.0f}M vs FY10-K ${ed_rev:,.0f}M).")

    fcf = ed_fcf if ed_fcf != 0 else float(yh_fcf or 0.0)
    shares = float(yh_shares) if (yh_shares and yh_shares > 0) else ed_shares
    if yh_shares and ed_shares > 0 and abs(ed_shares - yh_shares) / yh_shares > 0.15:
        notes.append(f"Shares updated to current diluted count ({yh_shares:,.1f}M vs 10-K {ed_shares:,.1f}M).")

    vals = {
        "revenue": round(rev, 2),
        "ebitda": round(ebitda, 2),
        "operating_income": round(float(u.get("operating_income", 0.0)), 2),
        "net_income": round(float(u.get("net_income", 0.0)), 2),
        "interest_expense": round(float(u.get("interest_expense", 0.0)), 2),
        "fcf": round(fcf, 2),
        "cash": round(cash, 2),
        "short_term_debt": round(float(u.get("short_term_debt", 0.0)), 2),
        "long_term_debt": round(float(u.get("long_term_debt", 0.0)), 2),
        "total_debt": round(debt, 2),
        "net_debt": round(debt - cash, 2),
        "equity": round(float(u.get("stockholders_equity", 0.0)), 2),
        "total_assets": round(float(u.get("total_assets", 0.0)), 2),
        "current_assets": round(float(u.get("current_assets", 0.0)), 2),
        "current_liabilities": round(float(u.get("current_liabilities", 0.0)), 2),
        "total_liabilities": round(float(u.get("total_liabilities", 0.0)), 2),
        "retained_earnings": round(float(u.get("retained_earnings", 0.0)), 2),
        "shares": round(shares, 2),
    }
    meta = {
        "status": status,
        "edgar_debt_m": ed_debt,
        "yahoo_debt_m": yh_debt,
        "reconciled_debt_m": vals["total_debt"],
        "edgar_ebitda_m": ed_ebitda,
        "yahoo_ebitda_m": yh_ebitda,
        "reconciled_ebitda_m": vals["ebitda"],
        "notes": notes,
    }
    return vals, meta


def _compute_dislocation(
    *,
    final_rating: str,
    merton_dd: float,
    altman_zone: str,
    upside_pct: float,
    street_rec: str | None,
    red_flags: int,
) -> dict[str, Any]:
    """Cross-Capital-Structure Dislocation Scanner (Credit vs. Equity signal divergence)."""
    r_idx = LADDER_IDX.get(final_rating, 10)
    credit_weak = r_idx >= LADDER_IDX["BB-"] or merton_dd < 2.5 or altman_zone == "DISTRESS" or red_flags > 0
    credit_fortress = r_idx <= LADDER_IDX["A-"] and merton_dd >= 4.5 and altman_zone != "DISTRESS"
    eq_bullish = (street_rec in ("strong_buy", "buy")) or upside_pct < -12.0
    eq_oversold = upside_pct >= 15.0

    if credit_weak and eq_bullish and upside_pct < -10.0:
        kind = "EQUITY_EUPHORIA_VS_CREDIT_STRESS"
        score = round(min(100.0, 50.0 + abs(upside_pct) * 0.7 + max(0.0, 3.0 - merton_dd) * 15.0), 1)
        note = "Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress."
    elif credit_fortress and eq_oversold:
        kind = "CREDIT_FORTRESS_VS_EQUITY_DISCOUNT"
        score = round(min(100.0, 50.0 + upside_pct * 0.8 + min(3.0, merton_dd - 3.0) * 8.0), 1)
        note = "Fortress IG balance sheet & low default risk trading at meaningful discount to intrinsic target."
    elif credit_weak and upside_pct > 25.0:
        kind = "ASYMMETRIC_HY_DELEVERAGING_OPTION"
        score = round(min(95.0, 45.0 + upside_pct * 0.6), 1)
        note = "High-yield/leveraged equity offers torque if deleveraging succeeds, but credit tail risk remains elevated."
    else:
        kind = "ALIGNED"
        score = 15.0
        note = "Credit risk pricing and equity valuation expectations are broadly aligned."
    return {"dislocation_type": kind, "dislocation_score": score, "rationale": note}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2: 60-Issuer Multi-Model Credit, Valuation, Stress & Dislocation Engine.")
    parser.add_argument("--tickers", help="Optional comma-separated ticker subset")
    parser.add_argument("--no-ledger", action="store_true", help="Skip appending to state/ratings_targets.jsonl")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(UNIVERSE_CFG.read_text(encoding="utf-8"))
    agency_map = yaml.safe_load(AGENCY_CFG.read_text(encoding="utf-8")).get("ratings", {}) if AGENCY_CFG.is_file() else {}
    overlay_map = yaml.safe_load(OVERLAY_CFG.read_text(encoding="utf-8")).get("overlays", {}) if OVERLAY_CFG.is_file() else {}
    macro = json.loads((SNAPSHOTS_DIR / "macro_latest.json").read_text(encoding="utf-8"))
    equities = json.loads((SNAPSHOTS_DIR / "equity_latest.json").read_text(encoding="utf-8"))
    raw_cons = json.loads((INTEL_DIR / "consensus_latest.json").read_text(encoding="utf-8")).get("issuers", {}) if (INTEL_DIR / "consensus_latest.json").is_file() else {}
    consensus_all = {k: _clean_consensus(v) for k, v in raw_cons.items() if isinstance(v, dict)}
    intel_all = json.loads((INTEL_DIR / "events_and_news_latest.json").read_text(encoding="utf-8")).get("issuers", {}) if (INTEL_DIR / "events_and_news_latest.json").is_file() else {}

    issuers = cfg["issuers"]
    if args.tickers:
        wanted = {t.strip().upper() for t in args.tickers.split(",") if t.strip()}
        issuers = [i for i in issuers if i["ticker"].upper() in wanted]

    # Compute live sector-median EV/EBITDA across the universe
    sec_mults: dict[str, list[float]] = {}
    for i in issuers:
        ev_eb = (consensus_all.get(i["ticker"]) or {}).get("ev_to_ebitda")
        if ev_eb and 3.0 <= float(ev_eb) <= 35.0:
            sec_mults.setdefault(i["sector"], []).append(float(ev_eb))
        else:
            sec_mults.setdefault(i["sector"], []).append(float(i.get("peer_ev_ebitda", 11.0)))
    sector_medians = {s: round(statistics.median(v), 2) for s, v in sec_mults.items()}

    rf = float(macro.get("series", {}).get("DGS10", {}).get("value", 4.5)) / 100.0
    taxonomy = yaml.safe_load(TAXONOMY_CFG.read_text(encoding="utf-8")) if TAXONOMY_CFG.is_file() else {}
    gics_meta_map = taxonomy.get("gics_sectors", {})
    sector_tickers_map: dict[str, list[str]] = {}
    for _i in issuers:
        sector_tickers_map.setdefault(_i["sector"], []).append(_i["ticker"])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    models: list[dict[str, Any]] = []
    as_of = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for issuer in issuers:
        tkr = issuer["ticker"]
        fpath = FUNDAMENTALS_DIR / f"{tkr}.json"
        if not fpath.is_file():
            continue
        fund = json.loads(fpath.read_text(encoding="utf-8"))
        quote = equities.get("quotes", {}).get(tkr, {})
        cons = consensus_all.get(tkr, {})
        intel = intel_all.get(tkr, {})
        sec_8k = intel.get("sec_8k", {})
        news = intel.get("news", {})
        agency = agency_map.get(tkr)
        overlay = overlay_map.get(tkr)
        sec_meta = gics_meta_map.get(issuer["sector"], {})

        vals, recon = _reconcile_financials(issuer, fund, cons)
        price = float(quote.get("price", 0.0))
        is_fin = bool(issuer.get("is_financial", False))
        mkt_cap = round(price * vals["shares"], 2) if (price > 0 and vals["shares"] > 0) else 0.0
        ev = round(mkt_cap + vals["net_debt"], 2) if (mkt_cap > 0 and not is_fin) else mkt_cap

        eb_margin = round((vals["ebitda"] / vals["revenue"]) * 100.0, 2) if vals["revenue"] > 0 else 0.0
        net_lev = round(vals["net_debt"] / vals["ebitda"], 2) if vals["ebitda"] > 0 else None
        gross_lev = round(vals["total_debt"] / vals["ebitda"], 2) if vals["ebitda"] > 0 else None
        int_cov = round(vals["ebitda"] / vals["interest_expense"], 2) if (vals["ebitda"] > 0 and vals["interest_expense"] > 0) else (25.0 if vals["ebitda"] > 0 and vals["net_debt"] < 0 else None)
        fcf_to_debt = round((vals["fcf"] / vals["total_debt"]) * 100.0, 2) if vals["total_debt"] > 0 else None
        roe_pct = round(float(cons["roe"]) * 100.0, 2) if cons.get("roe") is not None else (round((vals["net_income"] / vals["equity"]) * 100.0, 2) if vals["equity"] > 0 else None)

        # Path-A Covenant Headroom
        cov_result: dict[str, Any] = {"status": "N/A_FINANCIAL" if is_fin else "HOLD_NEGATIVE_EBITDA"}
        if not is_fin and vals["ebitda"] > 0:
            try:
                cov_result = covenant_headroom(
                    ebitda=vals["ebitda"],
                    total_debt=max(0.0, vals["total_debt"]),
                    interest_expense=max(1.0, vals["interest_expense"]),
                    covenant_ruleset_id=issuer.get("covenant_ruleset", "example-first-lien-v1"),
                    cash=max(0.0, vals["cash"]),
                    first_lien_debt=max(0.0, vals["total_debt"] * 0.60),
                    debt_service=max(1.0, vals["interest_expense"] + vals["total_debt"] * 0.03),
                )
            except Exception as exc:
                cov_result = {"status": "HOLD", "error": str(exc)}

        # 4 Independent Credit Models + Arbitration
        sp_anchor = compute_sp_anchor(
            cicra=int(issuer.get("cicra", 3)),
            revenue_m=vals["revenue"],
            ebitda_margin=eb_margin,
            net_lev=net_lev,
            int_cov=int_cov,
            fcf_to_debt=fcf_to_debt,
            is_financial=is_fin,
            roe_pct=roe_pct,
        )
        altman = compute_altman_z_double_prime(
            total_assets=vals["total_assets"],
            current_assets=vals["current_assets"],
            current_liabilities=vals["current_liabilities"],
            retained_earnings=vals["retained_earnings"],
            ebit=vals["operating_income"],
            mkt_cap=mkt_cap,
            total_liabilities=vals["total_liabilities"],
            is_financial=is_fin,
        )
        merton = compute_merton_structural(
            mkt_cap_m=mkt_cap,
            vol_e=float(quote.get("vol_1y_ann") or 0.30),
            st_debt_m=vals["short_term_debt"],
            lt_debt_m=vals["long_term_debt"],
            total_debt_m=vals["total_debt"],
            rf=rf,
        )
        credit_arb = arbitrate_credit_models(
            sp_anchor=sp_anchor,
            altman=altman,
            merton=merton,
            agency=agency,
            overlay=overlay,
            sec_8k=sec_8k,
            news=news,
            macro_series=macro.get("series", {}),
            sector_meta=sec_meta,
        )

        # 5-Approach Valuation Engine + Street Consensus Benchmark
        realized_beta = quote.get("beta_1y_realized")
        cfg_beta = float(issuer.get("beta", 1.1))
        beta_used = round(0.5 * float(realized_beta) + 0.5 * cfg_beta, 2) if (realized_beta and 0.3 <= float(realized_beta) <= 2.8) else cfg_beta
        val_block = compute_valuation(
            issuer=issuer,
            price=price,
            shares_m=vals["shares"],
            mkt_cap_m=mkt_cap,
            ebitda_m=vals["ebitda"],
            fcf_m=vals["fcf"],
            ni_m=vals["net_income"],
            equity_m=vals["equity"],
            total_debt_m=vals["total_debt"],
            net_debt_m=vals["net_debt"],
            cash_m=vals["cash"],
            rev_cagr_3y=fund.get("revenue_cagr_3y"),
            rf=rf,
            beta_used=beta_used,
            sector_median_ev_ebitda=sector_medians.get(issuer["sector"], 12.0),
            consensus=cons,
            overlay=overlay,
            news=news,
            credit_bucket=credit_arb["credit_bucket"],
            altman_zone=str(altman.get("zone", "SAFE")),
        )

        # 5-Scenario Macro & Supply-Chain Stress Test
        stress = run_macro_stress_scenarios(
            base_rating=credit_arb["final_rating"],
            base_target=val_block["target_price"],
            price=price,
            ebitda_m=vals["ebitda"],
            net_debt_m=vals["net_debt"],
            total_debt_m=vals["total_debt"],
            int_exp_m=vals["interest_expense"],
            is_financial=is_fin,
            supply_chain_exposure=str(issuer.get("supply_chain_exposure", "Moderate")),
            is_data_center_ai=bool(issuer.get("is_data_center_ai", False)),
        )

        # Credit vs Equity Dislocation Scanner
        disloc = _compute_dislocation(
            final_rating=credit_arb["final_rating"],
            merton_dd=merton["distance_to_default"],
            altman_zone=str(altman.get("zone", "SAFE")),
            upside_pct=val_block["upside_pct"],
            street_rec=cons.get("recommendation_key"),
            red_flags=int(sec_8k.get("red_flag_count", 0)),
        )

        l0_reasons = [r for cond, r in ((price <= 0, "missing_live_quote"), (vals["revenue"] <= 0, "missing_revenue"), (vals["shares"] <= 0, "missing_shares")) if cond]
        l0_status = "PASS" if not l0_reasons else ("HOLD" if price > 0 else "FAIL")

        model_body = {
            "schema_version": "3.0.0",
            "as_of": as_of,
            "ticker": tkr,
            "entity_name": fund.get("entity_name") or issuer["name"],
            "cik": issuer["cik"],
            "sic": sec_8k.get("sic", ""),
            "sic_description": sec_8k.get("sic_description", ""),
            "sector": issuer["sector"],
            "sub_industry": issuer.get("sub_industry", ""),
            "tech_segment": issuer.get("tech_segment"),
            "is_data_center_ai": bool(issuer.get("is_data_center_ai", False)),
            "supply_chain_exposure": str(issuer.get("supply_chain_exposure", "Moderate")),
            "credit_tier": issuer["credit_tier"],
            "is_financial": is_fin,
            "layer0_gate": {"status": l0_status, "reasons": l0_reasons},
            "reconciliation": recon,
            "market_observed": {
                "epistemic": quote.get("epistemic", "PENDING"),
                "price": price,
                "change_1d_pct": quote.get("change_1d_pct", 0.0),
                "return_3m_pct": quote.get("return_3m_pct"),
                "return_12m_pct": quote.get("return_12m_pct"),
                "max_drawdown_1y_pct": quote.get("max_drawdown_1y_pct"),
                "vol_1y_ann": quote.get("vol_1y_ann"),
                "beta_1y_realized": realized_beta,
                "fifty_two_week_low": quote.get("fifty_two_week_low", 0.0),
                "fifty_two_week_high": quote.get("fifty_two_week_high", 0.0),
                "market_cap_usd_m": mkt_cap,
                "enterprise_value_usd_m": ev,
                "risk_free_10y_pct": round(rf * 100.0, 2),
            },
            "fundamentals_observed": {
                "epistemic": fund.get("epistemic", "PENDING"),
                "filing": fund.get("filing", {}),
                "usd_millions": vals,
                "shares_millions": vals["shares"],
                "revenue_cagr_3y": fund.get("revenue_cagr_3y"),
                "revenue_history_usd_m": fund.get("revenue_history_usd_m", []),
            },
            "credit_calculated": {
                "epistemic": "CALCULATED",
                "ebitda_margin_pct": eb_margin,
                "gross_leverage_x": gross_lev,
                "net_leverage_x": net_lev,
                "interest_coverage_x": int_cov,
                "fcf_to_debt_pct": fcf_to_debt,
                "roe_pct": roe_pct,
                "shadow_rating": credit_arb["final_rating"],
                "credit_bucket": credit_arb["credit_bucket"],
                "shadow_pd_1y_bps": credit_arb["shadow_pd_1y_bps"],
                "lgd_assumed": credit_arb["lgd_assumed"],
                "fair_spread_bps": credit_arb["fair_spread_bps"],
                "benchmark_oas_bps": credit_arb["benchmark_oas_bps"],
                "benchmark_oas_series": credit_arb["benchmark_oas_series"],
                "covenant_gate": cov_result,
                "models": {
                    "sp_anchor": credit_arb["model_a_sp_anchor"],
                    "altman_z": credit_arb["model_b_altman"],
                    "merton_structural": credit_arb["model_c_merton"],
                    "agency_benchmark": credit_arb["model_d_agency"],
                },
                "rating_bridge": credit_arb["rating_bridge"],
                "arbitration_signal": credit_arb["arbitration_signal"],
                "hitl_divergence_flag": credit_arb["hitl_divergence_flag"],
            },
            "valuation_calculated": val_block,
            "qualitative_and_intel": {
                "overlay": overlay or {"credit_notch_adj": 0, "valuation_overlay_pct": 0.0, "moat": "Standard", "policy": "Standard", "catalyst": "None logged"},
                "sec_8k": sec_8k,
                "news": news,
                "dislocation": disloc,
            },
            "stress_scenarios": stress,
            "provenance": {
                "edgar_source_uri": fund.get("provenance", {}).get("source_uri", ""),
                "edgar_source_sha256": fund.get("provenance", {}).get("source_sha256", ""),
                "quote_source_uri": quote.get("source_uri", ""),
                "quote_source_sha256": quote.get("source_sha256", ""),
                "consensus_source_sha256": cons.get("source_sha256", ""),
                "sec_8k_source_sha256": sec_8k.get("source_sha256", ""),
                "fred_dgs10_sha256": macro.get("series", {}).get("DGS10", {}).get("source_sha256", ""),
                "formula_engine": "scripts/pipeline/run_models.py@v3.0.0",
            },
        }
        peers = [p for p in sector_tickers_map.get(issuer["sector"], []) if p != tkr]
        model_body["business_profile"] = build_issuer_business_profile(model_body, sec_meta, peers)
        model_body["provenance"]["model_sha256"] = _sha256_obj(model_body)
        (MODELS_DIR / f"{tkr}.model.json").write_text(json.dumps(model_body, indent=2) + "\n", encoding="utf-8")
        models.append(model_body)

    # Rollups: 11 GICS sectors, rating buckets, 5-scenario stress matrix, dislocations, 3 model books
    sectors: dict[str, list[dict[str, Any]]] = {}
    bucket_dist = {"IG": 0, "BB": 0, "B": 0, "CCC": 0}
    rating_dist: dict[str, int] = {}
    for m in models:
        sectors.setdefault(m["sector"], []).append(m)
        b = m["credit_calculated"]["credit_bucket"]
        bucket_dist[b] = bucket_dist.get(b, 0) + 1
        r = m["credit_calculated"]["shadow_rating"]
        rating_dist[r] = rating_dist.get(r, 0) + 1

    sector_summary = []
    for sec, rows in sorted(sectors.items()):
        levs = [x["credit_calculated"]["net_leverage_x"] for x in rows if x["credit_calculated"]["net_leverage_x"] is not None]
        ups = [x["valuation_calculated"]["upside_pct"] for x in rows]
        sector_summary.append({
            "sector": sec,
            "count": len(rows),
            "median_ev_ebitda": sector_medians.get(sec),
            "avg_net_leverage_x": round(sum(levs) / len(levs), 2) if levs else None,
            "avg_upside_pct": round(sum(ups) / len(ups), 2) if ups else 0.0,
            "total_mkt_cap_usd_b": round(sum(x["market_observed"]["market_cap_usd_m"] for x in rows) / 1000.0, 1),
        })

    # Book-wide 5-Scenario Stress Matrix
    stress_rollup = []
    for s_idx, sid in enumerate(("BASE", "RATES_PLUS_150", "RECESSION_SHOCK", "REFI_CRUNCH", "SUPPLY_CHAIN_SHOCK")):
        s_rows = [m["stress_scenarios"][s_idx] for m in models]
        fa = [m["ticker"] for m, sr in zip(models, s_rows) if sr["fallen_angel"]]
        breaches = [m["ticker"] for m, sr in zip(models, s_rows) if sr["covenant_breach"]]
        avg_ret = round(sum(sr["implied_return_pct"] for sr in s_rows) / max(1, len(s_rows)), 1)
        stress_rollup.append({
            "scenario_id": sid,
            "label": s_rows[0]["label"] if s_rows else sid,
            "fallen_angel_count": len(fa),
            "fallen_angels": fa,
            "covenant_breach_count": len(breaches),
            "covenant_breaches": breaches[:20],
            "avg_equity_return_pct": avg_ret,
        })
    (MODELS_DIR / "stress_matrix.json").write_text(json.dumps({"schema_version": "2.0.0", "as_of": as_of, "issuer_count": len(models), "scenarios": stress_rollup}, indent=2) + "\n", encoding="utf-8")

    # Credit-vs-Equity Dislocations + Model Books
    disloc_rows = sorted(
        [
            {
                "ticker": m["ticker"],
                "entity_name": m["entity_name"],
                "sector": m["sector"],
                "shadow_rating": m["credit_calculated"]["shadow_rating"],
                "agency_sp": m["credit_calculated"]["models"]["agency_benchmark"]["sp"],
                "merton_dd": m["credit_calculated"]["models"]["merton_structural"]["distance_to_default"],
                "altman_zone": m["credit_calculated"]["models"]["altman_z"]["zone"],
                "upside_pct": m["valuation_calculated"]["upside_pct"],
                "street_target": m["valuation_calculated"]["street_consensus"]["target_mean"],
                "adam_target": m["valuation_calculated"]["target_price"],
                "arbitration_signal": m["credit_calculated"]["arbitration_signal"],
                **m["qualitative_and_intel"]["dislocation"],
            }
            for m in models
            if m["qualitative_and_intel"]["dislocation"]["dislocation_type"] != "ALIGNED"
            or m["credit_calculated"]["hitl_divergence_flag"]
        ],
        key=lambda x: x["dislocation_score"],
        reverse=True,
    )
    model_books = {
        "fortress_ig_core": [m["ticker"] for m in sorted(models, key=lambda x: x["valuation_calculated"]["upside_pct"], reverse=True) if m["credit_calculated"]["credit_bucket"] == "IG" and m["valuation_calculated"]["upside_pct"] >= 5.0][:10],
        "crossover_rising_stars": [m["ticker"] for m in models if m["credit_calculated"]["credit_bucket"] in ("BB", "IG") and m["credit_calculated"]["arbitration_signal"] in ("RISING_STAR_CANDIDATE", "CONSTRUCTIVE_VS_AGENCY")][:10],
        "hy_distressed_watch": [m["ticker"] for m in sorted(models, key=lambda x: x["credit_calculated"]["models"]["merton_structural"]["distance_to_default"]) if m["credit_calculated"]["credit_bucket"] in ("B", "CCC")][:12],
    }
    (MODELS_DIR / "dislocations.json").write_text(
        json.dumps({"schema_version": "1.0.0", "as_of": as_of, "count": len(disloc_rows), "dislocations": disloc_rows, "model_books": model_books}, indent=2) + "\n",
        encoding="utf-8",
    )

    rollup_stats = emit_v303_analytics_rollups(
        models=models,
        taxonomy=taxonomy,
        stress_rollup=stress_rollup,
        model_books=model_books,
        models_dir=MODELS_DIR,
        as_of=as_of,
    )

    summary = {
        "schema_version": "3.0.0",
        "as_of": as_of,
        "universe_version": cfg.get("version", "2026.12-v30.3-120"),
        "issuer_count": len(models),
        "gics_sector_count": rollup_stats["sectors"],
        "datacenter_monitored_count": rollup_stats["datacenter"],
        "rating_band_distribution": rollup_stats["bands"],
        "layer0_pass_count": sum(1 for m in models if m["layer0_gate"]["status"] == "PASS"),
        "layer0_hold_count": sum(1 for m in models if m["layer0_gate"]["status"] == "HOLD"),
        "layer0_fail_count": sum(1 for m in models if m["layer0_gate"]["status"] == "FAIL"),
        "hitl_divergence_count": sum(1 for m in models if m["credit_calculated"]["hitl_divergence_flag"]),
        "macro_snapshot": {k: {"value": v.get("value"), "observation_date": v.get("observation_date"), "change_1y": v.get("change_1y"), "unit": v.get("unit")} for k, v in macro.get("series", {}).items()},
        "bucket_distribution": bucket_dist,
        "rating_distribution": rating_dist,
        "sector_summary": sector_summary,
        "stress_summary": stress_rollup,
        "model_books": model_books,
        "issuers": [
            {
                "ticker": m["ticker"],
                "entity_name": m["entity_name"],
                "sector": m["sector"],
                "sub_industry": m.get("sub_industry", ""),
                "tech_segment": m.get("tech_segment"),
                "is_data_center_ai": bool(m.get("is_data_center_ai", False)),
                "supply_chain_exposure": m.get("supply_chain_exposure", "Moderate"),
                "credit_tier": m["credit_tier"],
                "price": m["market_observed"]["price"],
                "change_1d_pct": m["market_observed"]["change_1d_pct"],
                "vol_1y_ann": m["market_observed"]["vol_1y_ann"],
                "market_cap_usd_b": round(m["market_observed"]["market_cap_usd_m"] / 1000.0, 1),
                "revenue_usd_b": round(m["fundamentals_observed"]["usd_millions"]["revenue"] / 1000.0, 1),
                "ebitda_usd_b": round(m["fundamentals_observed"]["usd_millions"]["ebitda"] / 1000.0, 1),
                "net_leverage_x": m["credit_calculated"]["net_leverage_x"],
                "interest_coverage_x": m["credit_calculated"]["interest_coverage_x"],
                "shadow_rating": m["credit_calculated"]["shadow_rating"],
                "credit_bucket": m["credit_calculated"]["credit_bucket"],
                "agency_sp": m["credit_calculated"]["models"]["agency_benchmark"]["sp"],
                "merton_rating": m["credit_calculated"]["models"]["merton_structural"]["implied_rating"],
                "merton_dd": m["credit_calculated"]["models"]["merton_structural"]["distance_to_default"],
                "altman_zone": m["credit_calculated"]["models"]["altman_z"]["zone"],
                "arbitration_signal": m["credit_calculated"]["arbitration_signal"],
                "confidence_band": m["credit_calculated"]["rating_bridge"].get("confidence_band", "MEDIUM"),
                "hitl_divergence_flag": m["credit_calculated"]["hitl_divergence_flag"],
                "shadow_pd_1y_bps": m["credit_calculated"]["shadow_pd_1y_bps"],
                "wacc_pct": m["valuation_calculated"]["wacc_pct"],
                "target_price": m["valuation_calculated"]["target_price"],
                "bear_target_price": m["valuation_calculated"]["bear_target_price"],
                "bull_target_price": m["valuation_calculated"]["bull_target_price"],
                "street_target_mean": m["valuation_calculated"]["street_consensus"]["target_mean"],
                "adam_vs_street_pct": m["valuation_calculated"]["street_consensus"]["adam_vs_street_pct"],
                "upside_pct": m["valuation_calculated"]["upside_pct"],
                "recommendation": m["valuation_calculated"]["recommendation"],
                "dislocation_type": m["qualitative_and_intel"]["dislocation"]["dislocation_type"],
                "sentiment_label": m["qualitative_and_intel"]["news"].get("sentiment_label", "NEUTRAL"),
                "reconciliation_status": m["reconciliation"]["status"],
                "layer0_status": m["layer0_gate"]["status"],
                "filing_period": m["fundamentals_observed"]["filing"].get("period_end", ""),
                "model_sha256": m["provenance"]["model_sha256"],
                "report_path": f"coverage/reports/{m['ticker']}_report.html",
                "deck_path": f"coverage/presentations/{m['ticker']}_ic_deck.html",
                "model_path": f"coverage/models/{m['ticker']}.model.json",
            }
            for m in models
        ],
    }
    (MODELS_DIR / "universe_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if not args.no_ledger and models:
        RATINGS_LEDGER.parent.mkdir(parents=True, exist_ok=True)
        prev_hash = "sha256:genesis"
        if RATINGS_LEDGER.is_file():
            lines = [ln for ln in RATINGS_LEDGER.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                prev_hash = json.loads(lines[-1]).get("record_hash", prev_hash)
        ev_entry = {"as_of": as_of, "issuer_count": len(models), "bucket_distribution": bucket_dist, "records": [{"ticker": x["ticker"], "price": x["price"], "target": x["target_price"], "street": x["street_target_mean"], "rating": x["shadow_rating"], "agency_sp": x["agency_sp"], "merton_dd": x["merton_dd"], "sha": x["model_sha256"]} for x in summary["issuers"]]}
        row = {"previous_hash": prev_hash, "record_hash": f"sha256:{_sha256_obj({'prev': prev_hash, 'e': ev_entry})}", "event": ev_entry}
        with RATINGS_LEDGER.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    print(
        f"Stage 2 v30.3 Complete: {summary['issuer_count']} issuers across {rollup_stats['sectors']} GICS sectors | "
        f"DC/AI={rollup_stats['datacenter']} | Buckets={bucket_dist} | Bands={rollup_stats['bands']} | "
        f"PASS={summary['layer0_pass_count']}, HITL={summary['hitl_divergence_count']}, Dislocations={len(disloc_rows)}"
    )
    return 0 if models else 4


if __name__ == "__main__":
    sys.exit(main())
