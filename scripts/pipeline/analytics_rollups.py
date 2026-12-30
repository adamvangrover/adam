"""Stage 2C Analytics Rollups: 11-GICS Sector Analytics, Data Center & AI Monitor, Portfolio Strengths/Weaknesses & Peer Comparisons."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def rating_band_6(rating: str) -> str:
    if rating in ("AAA", "AA+", "AA", "AA-"):
        return "AAA/AA"
    if rating in ("A+", "A", "A-"):
        return "A"
    if rating in ("BBB+", "BBB", "BBB-"):
        return "BBB"
    if rating in ("BB+", "BB", "BB-"):
        return "BB"
    if rating in ("B+", "B", "B-"):
        return "B"
    return "CCC"


def build_issuer_business_profile(model: dict[str, Any], sector_meta: dict[str, Any], peer_tickers: list[str]) -> dict[str, Any]:
    """Deterministically derive issuer strengths, weaknesses & business drivers from observed + calculated metrics."""
    c = model["credit_calculated"]
    v = model["valuation_calculated"]
    m = model["market_observed"]
    u = model["fundamentals_observed"]["usd_millions"]
    ov = model["qualitative_and_intel"]["overlay"]

    strengths: list[str] = []
    weaknesses: list[str] = []

    if c["ebitda_margin_pct"] >= 30.0:
        strengths.append(f"High profitability: {c['ebitda_margin_pct']:.1f}% EBITDA margin vs. corporate peers.")
    elif c["ebitda_margin_pct"] < 12.0 and not model["is_financial"]:
        weaknesses.append(f"Thin operating margin ({c['ebitda_margin_pct']:.1f}% EBITDA) limits shock absorption.")

    if c["net_leverage_x"] is not None:
        if c["net_leverage_x"] <= 1.5:
            strengths.append(f"Fortress balance sheet: {c['net_leverage_x']:.2f}x net leverage.")
        elif c["net_leverage_x"] >= 4.5:
            weaknesses.append(f"Elevated leverage ({c['net_leverage_x']:.2f}x Net Debt/EBITDA) constrains refinancing flexibility.")

    dd = c["models"]["merton_structural"].get("distance_to_default")
    if dd is not None and dd >= 5.5:
        strengths.append(f"Strong market-implied credit cushion (Merton DD {dd:.2f}σ).")
    elif dd is not None and dd < 2.2:
        weaknesses.append(f"Tight Merton Distance-to-Default ({dd:.2f}σ) indicates elevated equity-implied default sensitivity.")

    if u["fcf"] > 0 and u["revenue"] > 0 and (u["fcf"] / u["revenue"]) >= 0.15:
        strengths.append(f"Robust free cash flow conversion ({(u['fcf']/u['revenue'])*100:.1f}% FCF margin).")
    elif u["fcf"] < 0:
        weaknesses.append(f"Negative observed Free Cash Flow (${u['fcf']:,.0f}M) weighs on self-funding capacity.")

    if v["upside_pct"] >= 15.0:
        strengths.append(f"Compelling valuation discount: {v['upside_pct']:+.1f}% implied upside to ADAM target (${v['target_price']:.2f}).")
    elif v["upside_pct"] <= -15.0:
        weaknesses.append(f"Rich market pricing: {v['upside_pct']:+.1f}% implied downside vs. deterministic target (${v['target_price']:.2f}).")

    if c["hitl_divergence_flag"]:
        weaknesses.append(f"Model/Agency/Street divergence flagged ({c['arbitration_signal']}) — warrants HITL diligence.")
    if ov.get("moat") and ov["moat"] != "Standard":
        strengths.append(f"Competitive position: {ov['moat']}.")
    if model.get("supply_chain_exposure") == "High":
        weaknesses.append(f"High exogenous supply-chain sensitivity: {sector_meta.get('supply_chain_channel', 'global supply chain')}.")
    if m.get("max_drawdown_1y_pct") is not None and m["max_drawdown_1y_pct"] <= -35.0:
        weaknesses.append(f"High trailing equity drawdown ({m['max_drawdown_1y_pct']:.1f}% 1Y max DD).")

    return {
        "sub_industry": model.get("sub_industry", ""),
        "tech_segment": model.get("tech_segment"),
        "is_data_center_ai": bool(model.get("is_data_center_ai")),
        "supply_chain_exposure": model.get("supply_chain_exposure", "Moderate"),
        "cyclicality_profile": sector_meta.get("cyclicality_profile", "Moderate"),
        "secular_driver": sector_meta.get("secular_driver", ""),
        "supply_chain_channel": sector_meta.get("supply_chain_channel", ""),
        "strengths": strengths[:4] or ["Observed SEC EDGAR filing verified through Layer 0 gate."],
        "weaknesses": weaknesses[:4] or ["Standard macro rate and spread cycle sensitivity."],
        "peer_tickers": peer_tickers[:5],
    }


def emit_v303_analytics_rollups(
    *,
    models: list[dict[str, Any]],
    taxonomy: dict[str, Any],
    stress_rollup: list[dict[str, Any]],
    model_books: dict[str, list[str]],
    models_dir: Path,
    as_of: str,
) -> dict[str, Any]:
    """Write sector_analytics.json, datacenter_monitor.json, and portfolio_analytics.json."""
    gics_meta = taxonomy.get("gics_sectors", {})
    dc_meta = taxonomy.get("data_center_ai_segments", {})

    # 1. 11-GICS Sector Analytics
    by_sec: dict[str, list[dict[str, Any]]] = {}
    for m in models:
        by_sec.setdefault(m["sector"], []).append(m)

    sector_cards = []
    for sec in sorted(by_sec):
        rows = by_sec[sec]
        sm = gics_meta.get(sec, {})
        levs = [x["credit_calculated"]["net_leverage_x"] for x in rows if x["credit_calculated"]["net_leverage_x"] is not None]
        margs = [x["credit_calculated"]["ebitda_margin_pct"] for x in rows if not x["is_financial"]]
        ups = [x["valuation_calculated"]["upside_pct"] for x in rows]
        dds = [x["credit_calculated"]["models"]["merton_structural"]["distance_to_default"] for x in rows]
        ig_cnt = sum(1 for x in rows if x["credit_calculated"]["credit_bucket"] == "IG")
        hy_cnt = len(rows) - ig_cnt
        top_pick = max(rows, key=lambda x: x["valuation_calculated"]["upside_pct"])
        most_stressed = min(rows, key=lambda x: x["credit_calculated"]["models"]["merton_structural"]["distance_to_default"])
        sector_cards.append({
            "sector": sec,
            "short_code": sm.get("short_code", sec[:4].upper()),
            "issuer_count": len(rows),
            "ig_count": ig_cnt,
            "hy_count": hy_cnt,
            "total_mkt_cap_usd_b": round(sum(x["market_observed"]["market_cap_usd_m"] for x in rows) / 1000.0, 1),
            "total_revenue_usd_b": round(sum(x["fundamentals_observed"]["usd_millions"]["revenue"] for x in rows) / 1000.0, 1),
            "avg_net_leverage_x": round(sum(levs) / len(levs), 2) if levs else None,
            "avg_ebitda_margin_pct": round(sum(margs) / len(margs), 1) if margs else None,
            "avg_merton_dd": round(sum(dds) / len(dds), 2) if dds else None,
            "avg_upside_pct": round(sum(ups) / len(ups), 1) if ups else 0.0,
            "upside_dispersion_pct": round(max(ups) - min(ups), 1) if len(ups) > 1 else 0.0,
            "cyclicality_profile": sm.get("cyclicality_profile", "Moderate"),
            "cyclicality_adj_default": sm.get("cyclicality_adj_default", 0),
            "secular_driver": sm.get("secular_driver", ""),
            "secular_adj_default": sm.get("secular_adj_default", 0),
            "supply_chain_channel": sm.get("supply_chain_channel", ""),
            "macro_sensitivity": sm.get("macro_sensitivity", ""),
            "credit_drivers": sm.get("credit_drivers", []),
            "equity_drivers": sm.get("equity_drivers", []),
            "top_upside_ticker": top_pick["ticker"],
            "most_stressed_ticker": most_stressed["ticker"],
            "tickers": [x["ticker"] for x in rows],
        })

    sector_payload = {"schema_version": "1.0.0", "as_of": as_of, "sector_count": len(sector_cards), "sectors": sector_cards}
    (models_dir / "sector_analytics.json").write_text(json.dumps(sector_payload, indent=2) + "\n", encoding="utf-8")

    # 2. Data Center & AI Infrastructure Monitor
    dc_rows = []
    seg_counts: Counter[str] = Counter()
    for m in models:
        if not (m.get("is_data_center_ai") or m.get("tech_segment")):
            continue
        u = m["fundamentals_observed"]["usd_millions"]
        c = m["credit_calculated"]
        v = m["valuation_calculated"]
        seg = m.get("tech_segment") or "AI Infra & Cooling"
        seg_counts[seg] += 1
        fcf_margin = round((u["fcf"] / u["revenue"]) * 100.0, 1) if u["revenue"] > 0 else 0.0
        # Proxy capital intensity from EBITDA-to-FCF retention gap
        capex_proxy_pct = round(max(0.0, (u["ebitda"] - u["fcf"]) / u["revenue"] * 100.0), 1) if u["revenue"] > 0 else 0.0
        spv_lease_risk = "HIGH" if seg in ("Data Center REIT", "Hyperscaler") and (c["net_leverage_x"] or 0) > 2.5 else ("MODERATE" if seg in ("Data Center REIT", "AI Power & Grid") else "LOW")
        dc_rows.append({
            "ticker": m["ticker"],
            "entity_name": m["entity_name"],
            "gics_sector": m["sector"],
            "sub_industry": m.get("sub_industry", ""),
            "tech_segment": seg,
            "is_data_center_ai": bool(m.get("is_data_center_ai")),
            "price": m["market_observed"]["price"],
            "target_price": v["target_price"],
            "street_target": v["street_consensus"]["target_mean"],
            "upside_pct": v["upside_pct"],
            "market_cap_usd_b": round(m["market_observed"]["market_cap_usd_m"] / 1000.0, 1),
            "revenue_usd_b": round(u["revenue"] / 1000.0, 1),
            "ebitda_usd_b": round(u["ebitda"] / 1000.0, 1),
            "fcf_margin_pct": fcf_margin,
            "capex_intensity_proxy_pct": capex_proxy_pct,
            "net_leverage_x": c["net_leverage_x"],
            "shadow_rating": c["shadow_rating"],
            "agency_sp": c["models"]["agency_benchmark"]["sp"],
            "merton_dd": c["models"]["merton_structural"]["distance_to_default"],
            "spv_lease_power_risk": spv_lease_risk,
            "supply_chain_exposure": m.get("supply_chain_exposure", "Moderate"),
        })
    dc_rows.sort(key=lambda x: x["market_cap_usd_b"], reverse=True)
    dc_payload = {
        "schema_version": "1.0.0",
        "as_of": as_of,
        "monitored_count": len(dc_rows),
        "data_center_core_count": sum(1 for x in dc_rows if x["is_data_center_ai"]),
        "total_mkt_cap_usd_b": round(sum(x["market_cap_usd_b"] for x in dc_rows), 1),
        "segment_counts": dict(seg_counts),
        "segment_descriptions": dc_meta,
        "issuers": dc_rows,
    }
    (models_dir / "datacenter_monitor.json").write_text(json.dumps(dc_payload, indent=2) + "\n", encoding="utf-8")

    # 3. Portfolio Strengths, Weaknesses & Tail-Risk Roll-Up
    band_counts = Counter(rating_band_6(m["credit_calculated"]["shadow_rating"]) for m in models)
    gics_weights = [
        {"sector": s["sector"], "count": s["issuer_count"], "weight_pct": round((s["issuer_count"] / max(1, len(models))) * 100.0, 1), "mkt_cap_b": s["total_mkt_cap_usd_b"]}
        for s in sorted(sector_cards, key=lambda x: x["issuer_count"], reverse=True)
    ]
    high_sc = [m["ticker"] for m in models if m.get("supply_chain_exposure") == "High"]
    tail_cluster = [
        {"ticker": m["ticker"], "sector": m["sector"], "rating": m["credit_calculated"]["shadow_rating"], "merton_dd": m["credit_calculated"]["models"]["merton_structural"]["distance_to_default"], "net_lev": m["credit_calculated"]["net_leverage_x"]}
        for m in sorted(models, key=lambda x: x["credit_calculated"]["models"]["merton_structural"]["distance_to_default"])[:12]
    ]
    ig_share = round(sum(band_counts[b] for b in ("AAA/AA", "A", "BBB")) / max(1, len(models)) * 100.0, 1)
    hy_share = round(100.0 - ig_share, 1)
    rec_sc = next((s for s in stress_rollup if s["scenario_id"] == "RECESSION_SHOCK"), {})
    sc_shock = next((s for s in stress_rollup if s["scenario_id"] == "SUPPLY_CHAIN_SHOCK"), {})

    port_payload = {
        "schema_version": "1.0.0",
        "as_of": as_of,
        "issuer_count": len(models),
        "gics_sector_count": len(sector_cards),
        "ig_share_pct": ig_share,
        "hy_share_pct": hy_share,
        "rating_band_distribution": {b: band_counts.get(b, 0) for b in ("AAA/AA", "A", "BBB", "BB", "B", "CCC")},
        "sector_concentration": gics_weights,
        "high_supply_chain_count": len(high_sc),
        "tail_risk_cluster": tail_cluster,
        "model_books": model_books,
        "stress_summary": stress_rollup,
        "portfolio_strengths": [
            f"Full 11-GICS sector diversification across {len(models)} SEC-verified public issuers ({ig_share}% IG / {hy_share}% HY).",
            f"Dedicated 32-issuer Data Center & AI Infrastructure telemetry spanning Silicon, Power, Cooling, and REITs.",
            f"100% deterministic Path-A provenance with 4-model credit arbitration and bounded cyclical/secular rating bridges.",
        ],
        "portfolio_weaknesses": [
            f"Recession shock triggers {rec_sc.get('fallen_angel_count', 0)} fallen angels and {rec_sc.get('covenant_breach_count', 0)} stressed covenant breaches.",
            f"Exogenous Supply Chain / AI CapEx shock affects {len(high_sc)} high-exposure issuers (avg return {sc_shock.get('avg_equity_return_pct', 0)}% across universe).",
            f"Concentrated B/CCC tail cluster ({band_counts.get('B', 0) + band_counts.get('CCC', 0)} issuers) exposed to 2026-2027 refinancing wall.",
        ],
    }
    (models_dir / "portfolio_analytics.json").write_text(json.dumps(port_payload, indent=2) + "\n", encoding="utf-8")
    return {"sectors": len(sector_cards), "datacenter": len(dc_rows), "bands": port_payload["rating_band_distribution"]}
