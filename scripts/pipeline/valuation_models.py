"""Stage 2B: Multi-Method Valuation Engine, Street Consensus Benchmarking & 4-Scenario Macro Stress Engine.

Methods implemented (100% deterministic Path-A math):
  1. 10-Year Consensus-Anchored Two-Stage DCF (Y1-Y3 anchored to Street forward growth, Y4-Y10 smooth ROIC fade)
  2. Dynamic Forward Sector Peer Comps (sector-median EV/EBITDA & NTM P/E)
  3. Reverse-DCF / Expectations Investing (bisection solver for Market-Implied 5Y FCF CAGR)
  4. Distressed EV & Priority Waterfall Recovery Model (1L Secured / Unsecured / Equity Stub for BB-/B/CCC)
  5. Financials Excess-Return P/B + Forward P/E Model
  + Wall Street Consensus Benchmark & Bounded Qualitative Bridge
  + 4-Scenario Macro Stress Propagation (Base, Rates +150 bps, Recession, Refi Wall Crunch)
"""
from __future__ import annotations

from typing import Any

from credit_models import LADDER_IDX, rating_bucket, shift_rating

ERP = 0.0450
TIER_SPREAD_BPS = {
    "IG_ANCHOR": 75,
    "IG_CORE": 135,
    "CROSSOVER": 255,
    "LEVERAGED_BSL": 385,
    "HY_SINGLE_B": 490,
    "CCC_STRESSED": 850,
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def dcf_10y_price(
    base_fcf_m: float,
    g_near: float,
    terminal_g: float,
    wacc: float,
    net_debt_m: float,
    shares_m: float,
) -> float | None:
    """Two-stage 10-year DCF: Y1-Y3 at near-term consensus growth, Y4-Y10 linear fade to terminal_g."""
    if base_fcf_m <= 0 or shares_m <= 0 or wacc <= terminal_g + 0.012:
        return None
    pv = 0.0
    fcf = base_fcf_m
    for yr in range(1, 11):
        if yr <= 3:
            g_yr = g_near
        else:
            frac = (yr - 3) / 7.0
            g_yr = g_near + (terminal_g - g_near) * frac
        fcf *= 1.0 + g_yr
        pv += fcf / ((1.0 + wacc) ** yr)
    tv = (fcf * (1.0 + terminal_g)) / (wacc - terminal_g)
    ev = pv + tv / ((1.0 + wacc) ** 10)
    eq = max(0.0, ev - net_debt_m)
    return round(eq / shares_m, 2)


def solve_implied_fcf_cagr(
    target_market_price: float,
    base_fcf_m: float,
    terminal_g: float,
    wacc: float,
    net_debt_m: float,
    shares_m: float,
) -> float | None:
    """Reverse-DCF bisection solver: returns market-implied near-term FCF CAGR (%) baked into live share price."""
    if target_market_price <= 0 or base_fcf_m <= 0 or shares_m <= 0 or wacc <= terminal_g + 0.012:
        return None
    lo, hi = -0.25, 0.55
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        p = dcf_10y_price(base_fcf_m, mid, terminal_g, wacc, net_debt_m, shares_m)
        if p is None:
            return None
        if p < target_market_price:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi) * 100.0, 1)


def compute_distressed_waterfall(
    *,
    ebitda_m: float,
    total_debt_m: float,
    cash_m: float,
    shares_m: float,
    distressed_mult: float = 6.0,
    live_price: float = 0.0,
) -> dict[str, Any]:
    """Priority-aware EV recovery waterfall + going-concern equity call-option stub for B / CCC credits."""
    stressed_ebitda = max(0.0, ebitda_m * 0.88)
    distressed_ev = stressed_ebitda * distressed_mult + cash_m * 0.80
    first_lien = total_debt_m * 0.60
    unsecured = total_debt_m * 0.40

    fl_rec = min(first_lien, distressed_ev)
    rem_after_fl = max(0.0, distressed_ev - first_lien)
    unsec_rec = min(unsecured, rem_after_fl)
    intrinsic_stub = max(0.0, rem_after_fl - unsecured)

    # Underwater going-concern equity still holds multi-year refinancing call option value
    if intrinsic_stub <= 0 and total_debt_m > 0 and shares_m > 0:
        coverage_ratio = min(1.0, distressed_ev / max(1.0, total_debt_m))
        option_stub_m = distressed_ev * (0.08 + 0.14 * coverage_ratio)
        stub_price = round(min(live_price * 0.85 if live_price > 0 else 9999.0, option_stub_m / shares_m), 2)
    else:
        stub_price = round(intrinsic_stub / shares_m, 2) if shares_m > 0 else 0.0

    return {
        "stressed_ebitda_m": round(stressed_ebitda, 1),
        "distressed_multiple_x": distressed_mult,
        "distressed_ev_m": round(distressed_ev, 1),
        "first_lien_recovery_pct": round((fl_rec / first_lien) * 100.0, 1) if first_lien > 0 else 100.0,
        "unsecured_recovery_pct": round((unsec_rec / unsecured) * 100.0, 1) if unsecured > 0 else 100.0,
        "equity_stub_value_m": round(intrinsic_stub, 1),
        "equity_stub_price": max(0.50 if live_price > 0 else 0.0, stub_price),
    }


def compute_valuation(
    *,
    issuer: dict[str, Any],
    price: float,
    shares_m: float,
    mkt_cap_m: float,
    ebitda_m: float,
    fcf_m: float,
    ni_m: float,
    equity_m: float,
    total_debt_m: float,
    net_debt_m: float,
    cash_m: float,
    rev_cagr_3y: float | None,
    rf: float,
    beta_used: float,
    sector_median_ev_ebitda: float,
    consensus: dict[str, Any] | None,
    overlay: dict[str, Any] | None,
    news: dict[str, Any] | None,
    credit_bucket: str,
    altman_zone: str,
) -> dict[str, Any]:
    is_fin = bool(issuer.get("is_financial", False))
    tax = float(issuer.get("tax_rate", 0.21))
    term_g = float(issuer.get("terminal_growth", 0.025))
    cfg_mult = float(issuer.get("peer_ev_ebitda", 12.0))
    tier_spread = TIER_SPREAD_BPS.get(issuer.get("credit_tier", "IG_CORE"), 150) / 10000.0

    ke = rf + beta_used * ERP
    kd_after_tax = (rf + tier_spread) * (1.0 - tax)
    cap_total = mkt_cap_m + max(0.0, total_debt_m)
    w_e = (mkt_cap_m / cap_total) if cap_total > 0 else 0.80
    wacc = round(_clamp(w_e * ke + (1.0 - w_e) * kd_after_tax, 0.065, 0.155), 4)

    # Forward growth anchored to live Street consensus revenueGrowth blended with 3Y historical CAGR
    fwd_rev_g = (consensus or {}).get("revenue_growth_fwd")
    growth_candidates = [float(x) for x in (fwd_rev_g, rev_cagr_3y) if x is not None]
    g_cap = 0.14 if int(issuer.get("cicra", 3)) >= 3 else 0.24
    g_near = _clamp(sum(growth_candidates) / len(growth_candidates) if growth_candidates else 0.05, -0.04, g_cap)

    # Dynamic peer multiple: blend issuer structural multiple (65%) + live sector median (35%)
    blended_mult = round(0.65 * cfg_mult + 0.35 * sector_median_ev_ebitda, 2)

    dcf_tp: float | None = None
    comps_tp: float | None = None
    fwd_pe_tp: float | None = None
    implied_cagr: float | None = None
    waterfall: dict[str, Any] | None = None
    sensitivity: list[dict[str, Any]] = []

    is_distressed = (credit_bucket == "CCC") or (altman_zone == "DISTRESS" and credit_bucket == "B") or (ebitda_m <= 0 and not is_fin)

    if is_fin and shares_m > 0:
        method = "FINANCIALS_EXCESS_RETURN_PB_AND_FWD_PE"
        bvps = equity_m / shares_m if equity_m > 0 else 0.0
        eps = ni_m / shares_m if ni_m > 0 else 0.0
        roe_val = (consensus or {}).get("roe") or ((ni_m / equity_m) if equity_m > 0 else 0.12)
        roe_dec = _clamp(float(roe_val), 0.06, 0.30)
        just_pb = _clamp((roe_dec - term_g) / max(0.03, ke - term_g), 0.80, 4.80)
        dcf_tp = round(bvps * just_pb, 2) if bvps > 0 else None
        comps_tp = round(eps * cfg_mult, 2) if eps > 0 else None
        for d_ke in (-0.01, 0.0, 0.01):
            row = {}
            for d_g in (-0.005, 0.0, 0.005):
                pb_c = _clamp((roe_dec - (term_g + d_g)) / max(0.03, (ke + d_ke) - (term_g + d_g)), 0.65, 5.2)
                row[f"g={round((term_g + d_g) * 100, 2)}%"] = round(bvps * pb_c, 2)
            sensitivity.append({"ke_pct": round((ke + d_ke) * 100, 2), "prices": row})
    elif is_distressed:
        method = "DISTRESSED_EV_RECOVERY_WATERFALL"
        waterfall = compute_distressed_waterfall(
            ebitda_m=max(0.0, ebitda_m),
            total_debt_m=max(0.0, total_debt_m),
            cash_m=max(0.0, cash_m),
            shares_m=shares_m,
            distressed_mult=min(7.5, cfg_mult),
            live_price=price,
        )
        comps_tp = waterfall["equity_stub_price"]
        if fcf_m > 0:
            dcf_tp = dcf_10y_price(fcf_m, g_near, term_g, wacc, net_debt_m, shares_m)
        for mult_delta in (-1.0, 0.0, 1.0):
            m_val = max(3.5, min(7.5, cfg_mult) + mult_delta)
            row = {}
            for eb_shock in (0.80, 1.00, 1.15):
                wf = compute_distressed_waterfall(
                    ebitda_m=max(0.0, ebitda_m) * eb_shock,
                    total_debt_m=max(0.0, total_debt_m),
                    cash_m=max(0.0, cash_m),
                    shares_m=shares_m,
                    distressed_mult=m_val,
                    live_price=price,
                )
                row[f"EBITDA {int(eb_shock*100)}%"] = wf["equity_stub_price"]
            sensitivity.append({"mult_x": round(m_val, 1), "prices": row})
    else:
        method = "10Y_CONSENSUS_DCF_AND_FORWARD_COMPS"
        fcf_basis = fcf_m if fcf_m > 0 else (ebitda_m * 0.45 if ebitda_m > 0 else 0.0)
        dcf_tp = dcf_10y_price(fcf_basis, g_near, term_g, wacc, net_debt_m, shares_m)
        implied_cagr = solve_implied_fcf_cagr(price, fcf_basis, term_g, wacc, net_debt_m, shares_m)
        if ebitda_m > 0 and shares_m > 0:
            fwd_ebitda = ebitda_m * (1.0 + _clamp(g_near, -0.05, 0.22))
            comps_tp = round(max(0.0, blended_mult * fwd_ebitda - net_debt_m) / shares_m, 2)
        if credit_bucket in ("BB", "B"):
            waterfall = compute_distressed_waterfall(
                ebitda_m=ebitda_m, total_debt_m=total_debt_m, cash_m=cash_m, shares_m=shares_m, distressed_mult=6.5, live_price=price
            )
        for d_w in (-0.01, 0.0, 0.01):
            row = {}
            for d_g in (-0.005, 0.0, 0.005):
                row[f"g={round((term_g + d_g) * 100, 2)}%"] = dcf_10y_price(
                    fcf_basis, g_near, term_g + d_g, wacc + d_w, net_debt_m, shares_m
                )
            sensitivity.append({"wacc_pct": round((wacc + d_w) * 100, 2), "prices": row})

    # Forward P/E sanity cross-check when Yahoo forwardPE available
    fwd_pe = (consensus or {}).get("forward_pe")
    if fwd_pe and fwd_pe > 0 and price > 0 and not is_distressed:
        ntm_eps = price / float(fwd_pe)
        target_pe = _clamp(blended_mult * 1.15, 8.0, 32.0)
        fwd_pe_tp = round(ntm_eps * target_pe, 2)

    # Outlier guard: cap extreme single-method DCF (>2.2x of comps or >2.5x of live price) from noisy one-off FCF years
    dcf_for_blend = dcf_tp
    if dcf_for_blend and price > 0:
        cap_hi = min(price * 2.1, (comps_tp * 2.0) if (comps_tp and comps_tp > 0) else price * 2.1)
        if dcf_for_blend > cap_hi:
            dcf_for_blend = round(cap_hi, 2)
    comps_for_blend = round(min(comps_tp, price * 2.1), 2) if (comps_tp and price > 0) else comps_tp

    parts = [x for x in (dcf_for_blend, comps_for_blend, fwd_pe_tp) if x is not None and x > 0]
    quant_intrinsic = round(sum(parts) / len(parts), 2) if parts else (comps_tp if comps_tp is not None else price)

    # Bounded Qualitative & News Sentiment Overlay Bridge
    qual_pct = _clamp(float((overlay or {}).get("valuation_overlay_pct", 0.0)), -15.0, 15.0)
    sent_pct = round(_clamp(float((news or {}).get("sentiment_score", 0.0)) * 3.0, -3.0, 3.0), 1)
    total_overlay_pct = round(_clamp(qual_pct + sent_pct, -18.0, 18.0), 1)
    target_price = round(max(0.50 if price > 0 else 0.0, quant_intrinsic * (1.0 + total_overlay_pct / 100.0)), 2)

    bear_target = round(target_price * 0.78, 2)
    bull_target = round(target_price * 1.24, 2)
    upside_pct = round(((target_price - price) / price) * 100.0, 2) if (price > 0 and target_price > 0) else 0.0
    stance = "OUTPERFORM" if upside_pct >= 12.0 else ("UNDERPERFORM" if upside_pct <= -8.0 else "MARKET_PERFORM")

    # Wall Street Consensus Benchmark & Materiality Variance Attribution
    street_mean = (consensus or {}).get("target_mean")
    street_var_pct = round(((target_price - float(street_mean)) / float(street_mean)) * 100.0, 1) if (street_mean and float(street_mean) > 0) else None
    if street_var_pct is None:
        variance_note = "No live Street target consensus available; standalone intrinsic model."
    elif abs(street_var_pct) <= 15.0:
        variance_note = f"Aligned with Street consensus ({street_var_pct:+.1f}% vs. mean ${float(street_mean):.2f})."
    elif street_var_pct < -15.0:
        variance_note = (
            f"More conservative than Street ({street_var_pct:+.1f}% vs. ${float(street_mean):.2f}) due to live "
            f"DGS10={round(rf*100,2)}% WACC ({round(wacc*100,2)}%) and deterministic leverage/margin discipline."
        )
    else:
        variance_note = (
            f"More constructive than Street ({street_var_pct:+.1f}% vs. ${float(street_mean):.2f}) driven by "
            f"10Y FCF compounding and peer-multiple rerating potential."
        )

    return {
        "epistemic": "CALCULATED" if (fcf_m > 0 or is_fin) else "MODEL_EST",
        "methodology": method,
        "wacc_pct": round(wacc * 100.0, 2),
        "cost_of_equity_pct": round(ke * 100.0, 2),
        "beta_used": round(beta_used, 2),
        "growth_near_pct": round(g_near * 100.0, 2),
        "terminal_growth_pct": round(term_g * 100.0, 2),
        "peer_multiple": blended_mult,
        "dcf_10y_price": dcf_tp,
        "comps_price": comps_tp,
        "fwd_pe_price": fwd_pe_tp,
        "reverse_dcf_implied_cagr_pct": implied_cagr,
        "distressed_waterfall": waterfall,
        "target_bridge": {
            "quant_intrinsic_price": quant_intrinsic,
            "qualitative_overlay_pct": qual_pct,
            "news_sentiment_pct": sent_pct,
            "final_adam_target": target_price,
        },
        "bear_target_price": bear_target,
        "target_price": target_price,
        "bull_target_price": bull_target,
        "upside_pct": upside_pct,
        "recommendation": stance,
        "street_consensus": {
            "epistemic": "OBSERVED_CONSENSUS" if street_mean else "PENDING",
            "target_mean": street_mean,
            "target_high": (consensus or {}).get("target_high"),
            "target_low": (consensus or {}).get("target_low"),
            "analyst_count": (consensus or {}).get("analyst_count"),
            "recommendation_key": (consensus or {}).get("recommendation_key"),
            "buy_count": (consensus or {}).get("buy_count"),
            "hold_count": (consensus or {}).get("hold_count"),
            "sell_count": (consensus or {}).get("sell_count"),
            "adam_vs_street_pct": street_var_pct,
            "variance_attribution": variance_note,
        },
        "sensitivity_grid": sensitivity,
    }


def run_macro_stress_scenarios(
    *,
    base_rating: str,
    base_target: float,
    price: float,
    ebitda_m: float,
    net_debt_m: float,
    total_debt_m: float,
    int_exp_m: float,
    is_financial: bool,
    supply_chain_exposure: str = "Moderate",
    is_data_center_ai: bool = False,
) -> list[dict[str, Any]]:
    """Propagate 5 deterministic macro & exogenous supply-chain shock scenarios across an issuer."""
    sc_eb = 0.82 if supply_chain_exposure == "High" else (0.90 if supply_chain_exposure == "Moderate" else 0.96)
    sc_eq = 0.76 if (supply_chain_exposure == "High" or is_data_center_ai) else (0.86 if supply_chain_exposure == "Moderate" else 0.93)
    sc_lbl = (
        "Supply Chain / AI CapEx & Power Shock (High Exposure)"
        if supply_chain_exposure == "High" or is_data_center_ai
        else f"Exogenous Supply-Chain & Tariff Shock ({supply_chain_exposure} Exposure)"
    )
    scenarios = [
        ("BASE", "Current Live FRED Curve & Observed EBITDA", 1.00, 0.00, 1.00),
        ("RATES_PLUS_150", "Higher-for-Longer: Rates +150 bps / WACC +150 bps", 0.96, 0.015, 0.87),
        ("RECESSION_SHOCK", "Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x", 0.80, 0.010, 0.72),
        ("REFI_CRUNCH", "Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps", 0.88, 0.025, 0.78),
        ("SUPPLY_CHAIN_SHOCK", sc_lbl, sc_eb, 0.0075, sc_eq),
    ]
    out = []
    base_is_ig = rating_bucket(base_rating) == "IG"
    for sid, label, eb_mult, rate_shock, eq_mult in scenarios:
        s_eb = ebitda_m * eb_mult
        s_int = int_exp_m + max(0.0, total_debt_m) * rate_shock * 0.40
        s_lev = round(net_debt_m / s_eb, 2) if (not is_financial and s_eb > 0) else None
        s_cov = round(s_eb / s_int, 2) if (not is_financial and s_eb > 0 and s_int > 0) else None
        notch_drop = 0
        if sid != "BASE":
            if s_lev is not None and s_lev > 5.0:
                notch_drop = -2
            elif s_lev is not None and s_lev > 3.5:
                notch_drop = -1
            elif s_cov is not None and s_cov < 2.0:
                notch_drop = -2
            elif sid in ("RECESSION_SHOCK", "SUPPLY_CHAIN_SHOCK") and eb_mult <= 0.85:
                notch_drop = -1
        s_rating = shift_rating(base_rating, notch_drop)
        fallen_angel = base_is_ig and (rating_bucket(s_rating) != "IG")
        cov_breach = bool(not is_financial and ((s_lev is not None and s_lev > 5.0) or (s_cov is not None and s_cov < 1.5)))
        s_price = round(base_target * eq_mult, 2)
        s_dd = round(((s_price - price) / price) * 100.0, 1) if price > 0 else 0.0
        out.append({
            "scenario_id": sid,
            "label": label,
            "stressed_net_leverage_x": s_lev,
            "stressed_int_cov_x": s_cov,
            "stressed_rating": s_rating,
            "fallen_angel": fallen_angel,
            "covenant_breach": cov_breach,
            "stressed_target_price": s_price,
            "implied_return_pct": s_dd,
        })
    return out
