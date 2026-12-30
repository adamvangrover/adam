#!/usr/bin/env python3
"""Stage 2 Deterministic PDIL Financial Models, Shadow Credit Ratings, Covenants, and Target Prices.

    python3 scripts/pipeline/run_models.py [--tickers AAPL,MSFT]

Reads Stage 1 observed snapshots (FRED macro, Yahoo equity quotes, SEC EDGAR XBRL fundamentals)
and computes auditable credit metrics, covenant headroom, shadow ratings, 5-year DCF + comps
target prices, sensitivity grids, and W3C PROV-O lineage. Zero LLM math; 100% deterministic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adam.core.tools.covenants import covenant_headroom  # noqa: E402

UNIVERSE_CFG = REPO_ROOT / "config" / "coverage_universe.yaml"
FUNDAMENTALS_DIR = REPO_ROOT / "data" / "fundamentals"
SNAPSHOTS_DIR = REPO_ROOT / "data" / "market_snapshots"
MODELS_DIR = REPO_ROOT / "data" / "models"
RATINGS_LEDGER = REPO_ROOT / "state" / "ratings_targets.jsonl"

ERP = 0.0450  # Damodaran institutional implied Equity Risk Premium (4.50% at 5% 10Y)
TIER_SPREAD_BPS = {
    "IG_ANCHOR": 75,
    "IG_CORE": 135,
    "CROSSOVER": 255,
    "LEVERAGED_BSL": 385,
    "HY_CYCLICAL": 460,
}
RATING_SCALE: list[tuple[float, str, float, float]] = [
    # (min_score, rating, shadow_pd_bps, lgd) — calibrated to S&P corporate financial-risk distribution
    (93.0, "AAA", 2.0, 0.30),
    (85.0, "AA", 5.0, 0.32),
    (77.0, "A+", 9.0, 0.35),
    (70.0, "A", 14.0, 0.35),
    (62.0, "BBB+", 24.0, 0.38),
    (55.0, "BBB", 38.0, 0.40),
    (48.0, "BBB-", 65.0, 0.40),
    (41.0, "BB+", 115.0, 0.42),
    (34.0, "BB", 185.0, 0.45),
    (27.0, "BB-", 290.0, 0.45),
    (20.0, "B+", 440.0, 0.50),
    (12.0, "B", 680.0, 0.55),
    (-999.0, "CCC+", 1150.0, 0.60),
]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _score_credit(
    *,
    net_lev: float | None,
    int_cov: float | None,
    ebitda_margin: float,
    fcf_to_debt: float | None,
    revenue_m: float,
    is_financial: bool,
    roe_pct: float | None,
) -> tuple[float, str, float, float]:
    score = 46.0
    if is_financial:
        roe = roe_pct if roe_pct is not None else 10.0
        score = 44.0 + _clamp(roe * 1.4, -15.0, 26.0) + (12.0 if revenue_m > 40000 else 7.0 if revenue_m > 10000 else 0.0)
    else:
        if net_lev is not None:
            if net_lev <= 0.0:
                score += 22.0
            elif net_lev <= 1.0:
                score += 17.0
            elif net_lev <= 2.0:
                score += 10.0
            elif net_lev <= 3.0:
                score += 1.0
            elif net_lev <= 4.0:
                score -= 9.0
            elif net_lev <= 5.0:
                score -= 19.0
            else:
                score -= 28.0
        else:
            score -= 15.0

        if int_cov is not None:
            if int_cov >= 20.0:
                score += 14.0
            elif int_cov >= 10.0:
                score += 10.0
            elif int_cov >= 5.0:
                score += 4.0
            elif int_cov >= 2.5:
                score -= 6.0
            else:
                score -= 16.0

        score += _clamp((ebitda_margin - 18.0) * 0.30, -9.0, 9.0)
        if fcf_to_debt is not None:
            score += _clamp((fcf_to_debt - 20.0) * 0.18, -8.0, 8.0)
        if revenue_m >= 150000:
            score += 6.0
        elif revenue_m >= 40000:
            score += 3.0

    for min_s, rating, pd_bps, lgd in RATING_SCALE:
        if score >= min_s:
            return round(score, 1), rating, pd_bps, lgd
    return round(score, 1), "CCC+", 1150.0, 0.60


def _dcf_price(
    base_fcf_m: float,
    growth_y1: float,
    terminal_g: float,
    wacc: float,
    net_debt_m: float,
    shares_m: float,
) -> float | None:
    if base_fcf_m <= 0 or shares_m <= 0 or wacc <= terminal_g + 0.01:
        return None
    pv = 0.0
    fcf = base_fcf_m
    for yr in range(1, 6):
        g_yr = growth_y1 + (terminal_g - growth_y1) * ((yr - 1) / 4.0)
        fcf *= 1.0 + g_yr
        pv += fcf / ((1.0 + wacc) ** yr)
    tv = (fcf * (1.0 + terminal_g)) / (wacc - terminal_g)
    ev = pv + tv / ((1.0 + wacc) ** 5)
    eq = max(0.0, ev - net_debt_m)
    return round(eq / shares_m, 2)


def model_issuer(
    issuer: dict[str, Any],
    fund: dict[str, Any],
    quote: dict[str, Any],
    macro: dict[str, Any],
) -> dict[str, Any]:
    ticker = issuer["ticker"]
    u = fund.get("usd_millions", {})
    rev = float(u.get("revenue", 0.0))
    ebit = float(u.get("operating_income", 0.0))
    ebitda = float(u.get("ebitda", 0.0))
    ni = float(u.get("net_income", 0.0))
    int_exp = float(u.get("interest_expense", 0.0))
    fcf = float(u.get("fcf", 0.0))
    cash = float(u.get("cash_and_st_investments", 0.0))
    debt = float(u.get("total_debt", 0.0))
    net_debt = float(u.get("net_debt", debt - cash))
    equity = float(u.get("stockholders_equity", 0.0))
    shares = float(fund.get("shares_millions", 0.0))
    price = float(quote.get("price", 0.0))
    is_fin = bool(issuer.get("is_financial", False))

    rf = float(macro.get("series", {}).get("DGS10", {}).get("value", 4.5)) / 100.0
    hy_oas_bps = float(macro.get("series", {}).get("BAMLH0A0HYM2", {}).get("value", 3.5)) * 100.0
    ig_oas_bps = float(macro.get("series", {}).get("BAMLC0A0CM", {}).get("value", 0.9)) * 100.0

    mkt_cap = round(price * shares, 2) if (price > 0 and shares > 0) else 0.0
    ev = round(mkt_cap + net_debt, 2) if (mkt_cap > 0 and not is_fin) else mkt_cap

    ebitda_margin = round((ebitda / rev) * 100.0, 2) if rev > 0 else 0.0
    fcf_margin = round((fcf / rev) * 100.0, 2) if rev > 0 else 0.0
    gross_lev = round(debt / ebitda, 2) if ebitda > 0 else None
    net_lev = round(net_debt / ebitda, 2) if ebitda > 0 else None
    int_cov = round(ebitda / int_exp, 2) if (ebitda > 0 and int_exp > 0) else (99.0 if ebitda > 0 and debt < cash else None)
    fcf_to_debt = round((fcf / debt) * 100.0, 2) if debt > 0 else None
    roe_pct = round((ni / equity) * 100.0, 2) if equity > 0 else None
    ev_ebitda = round(ev / ebitda, 2) if (ev > 0 and ebitda > 0 and not is_fin) else None
    pe_ratio = round(mkt_cap / ni, 2) if (mkt_cap > 0 and ni > 0) else None
    pb_ratio = round(mkt_cap / equity, 2) if (mkt_cap > 0 and equity > 0) else None

    # Path-A Covenant Headroom check (non-financials with positive EBITDA)
    cov_result: dict[str, Any] = {"status": "N/A_FINANCIAL" if is_fin else "HOLD_INSUFFICIENT_EBITDA"}
    if not is_fin and ebitda > 0:
        try:
            cov_result = covenant_headroom(
                ebitda=ebitda,
                total_debt=max(0.0, debt),
                interest_expense=max(1.0, int_exp),
                covenant_ruleset_id=issuer.get("covenant_ruleset", "example-first-lien-v1"),
                cash=max(0.0, cash),
                first_lien_debt=max(0.0, debt * 0.65),
                debt_service=max(1.0, int_exp + debt * 0.03),
            )
        except Exception as exc:
            cov_result = {"status": "HOLD", "error": str(exc)}

    # Shadow Credit Rating & Structural PD
    credit_score, shadow_rating, shadow_pd_bps, lgd = _score_credit(
        net_lev=net_lev,
        int_cov=int_cov,
        ebitda_margin=ebitda_margin,
        fcf_to_debt=fcf_to_debt,
        revenue_m=rev,
        is_financial=is_fin,
        roe_pct=roe_pct,
    )
    fair_spread_bps = round(shadow_pd_bps * lgd + (45.0 if shadow_rating.startswith(("A", "BBB")) else 135.0), 1)
    bench_spread = ig_oas_bps if shadow_rating.startswith(("A", "BBB")) else hy_oas_bps

    # WACC & Valuation
    beta = float(issuer.get("beta", 1.1))
    tax = float(issuer.get("tax_rate", 0.21))
    term_g = float(issuer.get("terminal_growth", 0.025))
    peer_mult = float(issuer.get("peer_ev_ebitda", 12.0))
    tier_spread = TIER_SPREAD_BPS.get(issuer.get("credit_tier", "IG_CORE"), 150) / 10000.0
    ke = rf + beta * ERP
    kd_after_tax = (rf + tier_spread) * (1.0 - tax)
    cap_total = mkt_cap + max(0.0, debt)
    w_e = (mkt_cap / cap_total) if cap_total > 0 else 0.80
    wacc = round(_clamp(w_e * ke + (1.0 - w_e) * kd_after_tax, 0.065, 0.145), 4)

    raw_cagr = fund.get("revenue_cagr_3y")
    growth_y1 = _clamp(float(raw_cagr) if raw_cagr is not None else 0.05, -0.02, 0.22)

    valuation_method = "5Y_DCF_AND_PEER_EV_EBITDA"
    dcf_tp: float | None = None
    comps_tp: float | None = None
    sensitivity: list[dict[str, Any]] = []

    if is_fin and shares > 0:
        valuation_method = "EXCESS_RETURN_PB_AND_PEER_PE"
        bvps = equity / shares if equity > 0 else 0.0
        eps = ni / shares if ni > 0 else 0.0
        roe_dec = _clamp((roe_pct or 12.0) / 100.0, 0.06, 0.28)
        just_pb = _clamp((roe_dec - term_g) / max(0.03, ke - term_g), 0.75, 4.5)
        dcf_tp = round(bvps * just_pb, 2) if bvps > 0 else None
        comps_tp = round(eps * peer_mult, 2) if eps > 0 else None
        for d_ke in (-0.01, 0.0, 0.01):
            row_prices = {}
            for d_g in (-0.005, 0.0, 0.005):
                pb_cell = _clamp((roe_dec - (term_g + d_g)) / max(0.03, (ke + d_ke) - (term_g + d_g)), 0.6, 5.0)
                row_prices[f"g={round((term_g + d_g) * 100, 2)}%"] = round(bvps * pb_cell, 2)
            sensitivity.append({"ke_pct": round((ke + d_ke) * 100, 2), "prices": row_prices})
    else:
        fcf_basis = fcf if fcf > 0 else (ebitda * 0.45 if ebitda > 0 else 0.0)
        dcf_tp = _dcf_price(fcf_basis, growth_y1, term_g, wacc, net_debt, shares)
        if ebitda > 0 and shares > 0:
            comps_eq = max(0.0, peer_mult * ebitda - net_debt)
            comps_tp = round(comps_eq / shares, 2)
        for d_w in (-0.01, 0.0, 0.01):
            row_prices = {}
            for d_g in (-0.005, 0.0, 0.005):
                p_cell = _dcf_price(fcf_basis, growth_y1, term_g + d_g, wacc + d_w, net_debt, shares)
                row_prices[f"g={round((term_g + d_g) * 100, 2)}%"] = p_cell
            sensitivity.append({"wacc_pct": round((wacc + d_w) * 100, 2), "prices": row_prices})

    valid_tps = [x for x in (dcf_tp, comps_tp) if x is not None and x > 0]
    target_price = round(sum(valid_tps) / len(valid_tps), 2) if valid_tps else (price if price > 0 else 0.0)
    bear_target = round(target_price * 0.80, 2)
    bull_target = round(target_price * 1.22, 2)
    upside_pct = round(((target_price - price) / price) * 100.0, 2) if (price > 0 and target_price > 0) else 0.0

    if upside_pct >= 12.0:
        stance = "OUTPERFORM"
    elif upside_pct <= -8.0:
        stance = "UNDERPERFORM"
    else:
        stance = "MARKET_PERFORM"

    # Layer 0 Evidence Gate
    l0_reasons = []
    if price <= 0:
        l0_reasons.append("missing_live_quote")
    if rev <= 0:
        l0_reasons.append("missing_observed_revenue")
    if shares <= 0:
        l0_reasons.append("missing_shares_outstanding")
    if not valid_tps:
        l0_reasons.append("valuation_requires_manual_override")
    l0_status = "PASS" if not l0_reasons else ("HOLD" if price > 0 and rev > 0 else "FAIL")

    as_of = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    model_body = {
        "schema_version": "1.0.0",
        "as_of": as_of,
        "ticker": ticker,
        "entity_name": fund.get("entity_name") or issuer["name"],
        "cik": issuer["cik"],
        "sector": issuer["sector"],
        "credit_tier": issuer["credit_tier"],
        "is_financial": is_fin,
        "layer0_gate": {"status": l0_status, "reasons": l0_reasons},
        "market_observed": {
            "epistemic": quote.get("epistemic", "PENDING"),
            "price": price,
            "change_1d_pct": quote.get("change_1d_pct", 0.0),
            "fifty_two_week_low": quote.get("fifty_two_week_low", 0.0),
            "fifty_two_week_high": quote.get("fifty_two_week_high", 0.0),
            "market_cap_usd_m": mkt_cap,
            "enterprise_value_usd_m": ev,
            "risk_free_10y_pct": round(rf * 100.0, 2),
        },
        "fundamentals_observed": {
            "epistemic": fund.get("epistemic", "PENDING"),
            "filing": fund.get("filing", {}),
            "usd_millions": u,
            "shares_millions": shares,
            "revenue_cagr_3y": raw_cagr,
            "revenue_history_usd_m": fund.get("revenue_history_usd_m", []),
        },
        "credit_calculated": {
            "epistemic": "CALCULATED",
            "ebitda_margin_pct": ebitda_margin,
            "fcf_margin_pct": fcf_margin,
            "gross_leverage_x": gross_lev,
            "net_leverage_x": net_lev,
            "interest_coverage_x": int_cov,
            "fcf_to_debt_pct": fcf_to_debt,
            "roe_pct": roe_pct,
            "credit_score": credit_score,
            "shadow_rating": shadow_rating,
            "shadow_pd_1y_bps": shadow_pd_bps,
            "lgd_assumed": lgd,
            "fair_spread_bps": fair_spread_bps,
            "benchmark_oas_bps": round(bench_spread, 1),
            "covenant_gate": cov_result,
        },
        "valuation_calculated": {
            "epistemic": "CALCULATED" if (fcf > 0 or is_fin) else "MODEL_EST",
            "methodology": valuation_method,
            "wacc_pct": round(wacc * 100.0, 2),
            "cost_of_equity_pct": round(ke * 100.0, 2),
            "growth_y1_pct": round(growth_y1 * 100.0, 2),
            "terminal_growth_pct": round(term_g * 100.0, 2),
            "peer_multiple": peer_mult,
            "ev_ebitda_x": ev_ebitda,
            "pe_ratio_x": pe_ratio,
            "pb_ratio_x": pb_ratio,
            "dcf_implied_price": dcf_tp,
            "comps_implied_price": comps_tp,
            "bear_target_price": bear_target,
            "target_price": target_price,
            "bull_target_price": bull_target,
            "upside_pct": upside_pct,
            "recommendation": stance,
            "sensitivity_grid": sensitivity,
        },
        "provenance": {
            "edgar_source_uri": fund.get("provenance", {}).get("source_uri", ""),
            "edgar_source_sha256": fund.get("provenance", {}).get("source_sha256", ""),
            "quote_source_uri": quote.get("source_uri", ""),
            "quote_source_sha256": quote.get("source_sha256", ""),
            "fred_dgs10_sha256": macro.get("series", {}).get("DGS10", {}).get("source_sha256", ""),
            "formula_engine": "scripts/pipeline/run_models.py@v1.0.0",
        },
    }
    model_body["provenance"]["model_sha256"] = _sha256_obj(model_body)
    return model_body


def _append_ratings_ledger(models: list[dict[str, Any]]) -> int:
    RATINGS_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    prev_hash = "sha256:genesis"
    if RATINGS_LEDGER.is_file():
        lines = [ln for ln in RATINGS_LEDGER.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            try:
                prev_hash = json.loads(lines[-1]).get("record_hash", prev_hash)
            except json.JSONDecodeError:
                pass
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    entry = {
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_date": run_date,
        "issuer_count": len(models),
        "pass_count": sum(1 for m in models if m["layer0_gate"]["status"] == "PASS"),
        "records": [
            {
                "ticker": m["ticker"],
                "price": m["market_observed"]["price"],
                "target_price": m["valuation_calculated"]["target_price"],
                "upside_pct": m["valuation_calculated"]["upside_pct"],
                "recommendation": m["valuation_calculated"]["recommendation"],
                "shadow_rating": m["credit_calculated"]["shadow_rating"],
                "shadow_pd_1y_bps": m["credit_calculated"]["shadow_pd_1y_bps"],
                "net_leverage_x": m["credit_calculated"]["net_leverage_x"],
                "layer0_status": m["layer0_gate"]["status"],
                "model_sha256": m["provenance"]["model_sha256"],
            }
            for m in models
        ],
    }
    record_hash = f"sha256:{_sha256_obj({'prev': prev_hash, 'entry': entry})}"
    row = {"previous_hash": prev_hash, "record_hash": record_hash, "event": entry}
    with RATINGS_LEDGER.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return len(models)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2: Compute deterministic credit, rating, and valuation models.")
    parser.add_argument("--tickers", help="Optional comma-separated ticker subset")
    parser.add_argument("--no-ledger", action="store_true", help="Skip appending to state/ratings_targets.jsonl")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(UNIVERSE_CFG.read_text(encoding="utf-8"))
    macro = json.loads((SNAPSHOTS_DIR / "macro_latest.json").read_text(encoding="utf-8"))
    equities = json.loads((SNAPSHOTS_DIR / "equity_latest.json").read_text(encoding="utf-8"))
    issuers = cfg["issuers"]
    if args.tickers:
        wanted = {t.strip().upper() for t in args.tickers.split(",") if t.strip()}
        issuers = [i for i in issuers if i["ticker"].upper() in wanted]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    models: list[dict[str, Any]] = []
    for issuer in issuers:
        ticker = issuer["ticker"]
        fpath = FUNDAMENTALS_DIR / f"{ticker}.json"
        if not fpath.is_file():
            continue
        fund = json.loads(fpath.read_text(encoding="utf-8"))
        quote = equities.get("quotes", {}).get(ticker, {})
        m = model_issuer(issuer, fund, quote, macro)
        (MODELS_DIR / f"{ticker}.model.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        models.append(m)

    # Sector & Rating distributions for Macro Outlook & Coverage Hub
    sectors: dict[str, list[dict[str, Any]]] = {}
    rating_dist: dict[str, int] = {}
    for m in models:
        sectors.setdefault(m["sector"], []).append(m)
        r = m["credit_calculated"]["shadow_rating"]
        rating_dist[r] = rating_dist.get(r, 0) + 1

    sector_summary = []
    for sec, rows in sorted(sectors.items()):
        levs = [x["credit_calculated"]["net_leverage_x"] for x in rows if x["credit_calculated"]["net_leverage_x"] is not None]
        upsides = [x["valuation_calculated"]["upside_pct"] for x in rows]
        sector_summary.append({
            "sector": sec,
            "count": len(rows),
            "avg_net_leverage_x": round(sum(levs) / len(levs), 2) if levs else None,
            "avg_upside_pct": round(sum(upsides) / len(upsides), 2) if upsides else 0.0,
            "total_mkt_cap_usd_b": round(sum(x["market_observed"]["market_cap_usd_m"] for x in rows) / 1000.0, 1),
        })

    summary = {
        "schema_version": "1.0.0",
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "universe_version": cfg.get("version", "2026.12-v1"),
        "issuer_count": len(models),
        "layer0_pass_count": sum(1 for m in models if m["layer0_gate"]["status"] == "PASS"),
        "layer0_hold_count": sum(1 for m in models if m["layer0_gate"]["status"] == "HOLD"),
        "layer0_fail_count": sum(1 for m in models if m["layer0_gate"]["status"] == "FAIL"),
        "macro_snapshot": {
            k: {"value": v.get("value"), "observation_date": v.get("observation_date"), "change_1y": v.get("change_1y"), "unit": v.get("unit")}
            for k, v in macro.get("series", {}).items()
        },
        "rating_distribution": rating_dist,
        "sector_summary": sector_summary,
        "issuers": [
            {
                "ticker": m["ticker"],
                "entity_name": m["entity_name"],
                "sector": m["sector"],
                "credit_tier": m["credit_tier"],
                "price": m["market_observed"]["price"],
                "change_1d_pct": m["market_observed"]["change_1d_pct"],
                "market_cap_usd_b": round(m["market_observed"]["market_cap_usd_m"] / 1000.0, 1),
                "revenue_usd_b": round(m["fundamentals_observed"]["usd_millions"].get("revenue", 0.0) / 1000.0, 1),
                "ebitda_usd_b": round(m["fundamentals_observed"]["usd_millions"].get("ebitda", 0.0) / 1000.0, 1),
                "net_leverage_x": m["credit_calculated"]["net_leverage_x"],
                "interest_coverage_x": m["credit_calculated"]["interest_coverage_x"],
                "shadow_rating": m["credit_calculated"]["shadow_rating"],
                "shadow_pd_1y_bps": m["credit_calculated"]["shadow_pd_1y_bps"],
                "wacc_pct": m["valuation_calculated"]["wacc_pct"],
                "target_price": m["valuation_calculated"]["target_price"],
                "bear_target_price": m["valuation_calculated"]["bear_target_price"],
                "bull_target_price": m["valuation_calculated"]["bull_target_price"],
                "upside_pct": m["valuation_calculated"]["upside_pct"],
                "recommendation": m["valuation_calculated"]["recommendation"],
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
        _append_ratings_ledger(models)
    print(
        f"Stage 2 Models Complete: {summary['issuer_count']} issuers "
        f"(PASS={summary['layer0_pass_count']}, HOLD={summary['layer0_hold_count']}, FAIL={summary['layer0_fail_count']})"
    )
    return 0 if models else 4


if __name__ == "__main__":
    sys.exit(main())
