"""Stage 2A: Four Independent Institutional Credit Rating Models + Divergence Arbitration + Qualitative Bridge.

Models implemented (100% deterministic Path-A math, zero external deps beyond stdlib):
  1. Model A — S&P-Style Corporate Anchor Matrix (Business Risk Profile 1..6 x Financial Risk Profile 1..6)
  2. Model B — Altman Z'' Early-Warning Distress Score (Safe / Grey / Distress)
  3. Model C — Merton / KMV Structural Distance-to-Default (iterative solver using live 252d sigma_E & DGS10)
  4. Model D — Agency Benchmark (S&P / Moody's) & Live FRED Spread Curve Arbitration + Bounded Qualitative Overlays
"""
from __future__ import annotations

import math
from typing import Any

# 19-notch canonical S&P ladder (index 0 = AAA strongest, 18 = CCC- weakest)
LADDER: tuple[str, ...] = (
    "AAA", "AA+", "AA", "AA-", "A+", "A", "A-",
    "BBB+", "BBB", "BBB-",
    "BB+", "BB", "BB-",
    "B+", "B", "B-",
    "CCC+", "CCC", "CCC-",
)
LADDER_IDX: dict[str, int] = {r: i for i, r in enumerate(LADDER)}

# Approximate 1Y structural PD (bps) and LGD per notch
NOTCH_PD_BPS: dict[str, float] = {
    "AAA": 2, "AA+": 3, "AA": 5, "AA-": 7, "A+": 10, "A": 15, "A-": 22,
    "BBB+": 32, "BBB": 48, "BBB-": 75,
    "BB+": 125, "BB": 195, "BB-": 295,
    "B+": 430, "B": 640, "B-": 920,
    "CCC+": 1450, "CCC": 2200, "CCC-": 3200,
}
NOTCH_LGD: dict[str, float] = {
    r: (0.35 if i <= 9 else 0.45 if i <= 12 else 0.52 if i <= 15 else 0.62)
    for i, r in enumerate(LADDER)
}

# Authentic S&P-style 6x6 Anchor Matrix: rows = BRP (1=Excellent..6=Vulnerable), cols = FRP (1=Minimal..6=Highly Lev)
BRP_FRP_MATRIX: tuple[tuple[str, ...], ...] = (
    ("AAA",  "AA+", "AA-", "A",    "BBB+", "BBB-"),  # BRP 1: Excellent
    ("AA+",  "AA-", "A",   "BBB+", "BBB-", "BB+"),   # BRP 2: Strong
    ("A",    "A-",  "BBB+","BBB-", "BB",   "B+"),    # BRP 3: Satisfactory
    ("BBB+", "BBB-","BB+", "BB",   "BB-",  "B"),     # BRP 4: Fair
    ("BB+",  "BB",  "BB-", "B+",   "B",    "B-"),    # BRP 5: Weak
    ("BB-",  "B+",  "B",   "B-",   "CCC+", "CCC"),   # BRP 6: Vulnerable
)


def rating_bucket(rating: str) -> str:
    idx = LADDER_IDX.get(rating, 14)
    if idx <= 9:
        return "IG"
    if idx <= 12:
        return "BB"
    if idx <= 15:
        return "B"
    return "CCC"


def shift_rating(rating: str, notches_stronger: int) -> str:
    """Positive notches_stronger improves rating (lower index); negative weakens rating."""
    idx = LADDER_IDX.get(rating, 9)
    new_idx = max(0, min(len(LADDER) - 1, idx - int(notches_stronger)))
    return LADDER[new_idx]


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def compute_sp_anchor(
    *,
    cicra: int,
    revenue_m: float,
    ebitda_margin: float,
    net_lev: float | None,
    int_cov: float | None,
    fcf_to_debt: float | None,
    is_financial: bool,
    roe_pct: float | None,
) -> dict[str, Any]:
    """Model A: S&P Corporate BRP (1..6) x FRP (1..6) Anchor Rating."""
    # Business Risk Profile (1=Excellent .. 6=Vulnerable)
    brp_raw = float(cicra)
    if revenue_m >= 150000 and ebitda_margin >= 25.0:
        brp_raw -= 1.0
    elif revenue_m >= 50000 and ebitda_margin >= 18.0:
        brp_raw -= 0.5
    elif revenue_m < 10000 or ebitda_margin < 8.0:
        brp_raw += 1.0
    if ebitda_margin < 0.0:
        brp_raw += 1.5
    brp = max(1, min(6, int(round(brp_raw))))

    # Financial Risk Profile (1=Minimal .. 6=Highly Leveraged)
    if is_financial:
        roe = roe_pct if roe_pct is not None else 10.0
        frp = 2 if roe >= 15.0 else (3 if roe >= 10.0 else (4 if roe >= 5.0 else 5))
    else:
        if net_lev is None or ebitda_margin <= 0.0:
            frp = 6
        elif net_lev <= 0.75 and (int_cov is None or int_cov >= 12.0):
            frp = 1
        elif net_lev <= 1.75 and (int_cov is None or int_cov >= 7.0):
            frp = 2
        elif net_lev <= 2.85 and (int_cov is None or int_cov >= 4.5):
            frp = 3
        elif net_lev <= 4.0 and (int_cov is None or int_cov >= 2.5):
            frp = 4
        elif net_lev <= 5.5 and (int_cov is None or int_cov >= 1.5):
            frp = 5
        else:
            frp = 6
        if fcf_to_debt is not None and fcf_to_debt < 0.0 and frp < 6:
            frp += 1

    anchor = BRP_FRP_MATRIX[brp - 1][frp - 1]
    return {"brp": brp, "frp": frp, "anchor_rating": anchor, "cicra": cicra}


def compute_altman_z_double_prime(
    *,
    total_assets: float,
    current_assets: float,
    current_liabilities: float,
    retained_earnings: float,
    ebit: float,
    mkt_cap: float,
    total_liabilities: float,
    is_financial: bool,
) -> dict[str, Any]:
    """Model B: Altman Z'' Score (non-manufacturing / general corporate distress model)."""
    if is_financial or total_assets <= 0 or total_liabilities <= 0:
        return {"z_score": None, "zone": "N/A_FINANCIAL" if is_financial else "INSUFFICIENT_DATA", "implied_rating": None}
    wc = current_assets - current_liabilities if (current_assets > 0 or current_liabilities > 0) else 0.0
    x1 = wc / total_assets
    x2 = retained_earnings / total_assets
    x3 = ebit / total_assets
    x4 = mkt_cap / total_liabilities
    z = round(6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4, 2)
    if z > 2.60:
        zone = "SAFE"
    elif z >= 1.10:
        zone = "GREY"
    else:
        zone = "DISTRESS"

    # Standard Altman Z'' -> S&P bond rating equivalent
    if z >= 8.15:
        imp = "AAA"
    elif z >= 7.00:
        imp = "AA"
    elif z >= 6.25:
        imp = "A"
    elif z >= 5.25:
        imp = "BBB+"
    elif z >= 4.50:
        imp = "BBB"
    elif z >= 3.75:
        imp = "BBB-"
    elif z >= 3.00:
        imp = "BB+"
    elif z >= 2.30:
        imp = "BB"
    elif z >= 1.75:
        imp = "BB-"
    elif z >= 1.20:
        imp = "B+"
    elif z >= 0.50:
        imp = "B"
    elif z >= -0.50:
        imp = "B-"
    else:
        imp = "CCC+"
    return {"z_score": z, "zone": zone, "implied_rating": imp}


def compute_merton_structural(
    *,
    mkt_cap_m: float,
    vol_e: float,
    st_debt_m: float,
    lt_debt_m: float,
    total_debt_m: float,
    rf: float,
) -> dict[str, Any]:
    """Model C: Iterative Merton / KMV Structural Distance-to-Default & 1Y Market-Implied EDF."""
    debt_barrier = (st_debt_m + 0.5 * lt_debt_m) if (st_debt_m > 0 or lt_debt_m > 0) else (0.75 * total_debt_m)
    debt_barrier = max(debt_barrier, 0.5 * total_debt_m)
    if mkt_cap_m <= 0 or debt_barrier <= 0:
        return {
            "debt_barrier_m": round(debt_barrier, 1),
            "asset_value_m": round(mkt_cap_m, 1),
            "asset_vol_ann": round(vol_e, 4),
            "distance_to_default": 8.0,
            "edf_1y_bps": 2.0,
            "implied_rating": "AA+",
        }

    sigma_e = max(0.12, min(1.80, vol_e))
    v_a = mkt_cap_m + debt_barrier
    sigma_a = sigma_e * (mkt_cap_m / v_a)
    t_horizon = 1.0

    for _ in range(18):
        sigma_a = max(0.05, min(1.50, sigma_a))
        denom = sigma_a * math.sqrt(t_horizon)
        d1 = (math.log(v_a / debt_barrier) + (rf + 0.5 * sigma_a * sigma_a) * t_horizon) / denom
        d2 = d1 - denom
        nd1 = max(1e-6, _norm_cdf(d1))
        nd2 = _norm_cdf(d2)
        v_next = mkt_cap_m + debt_barrier * math.exp(-rf * t_horizon) * nd2
        v_next = max(mkt_cap_m * 1.001, v_next)
        sig_next = sigma_e * (mkt_cap_m / (v_next * nd1))
        if abs(v_next - v_a) / v_a < 1e-4 and abs(sig_next - sigma_a) < 1e-4:
            v_a, sigma_a = v_next, sig_next
            break
        v_a, sigma_a = 0.5 * (v_a + v_next), 0.5 * (sigma_a + sig_next)

    dd = (math.log(v_a / debt_barrier) + (rf - 0.5 * sigma_a * sigma_a) * t_horizon) / max(0.05, sigma_a)
    dd = max(-3.0, min(10.0, dd))

    # Empirical KMV heavy-tailed DD -> (Merton-Implied Rating, Empirical 1Y EDF bps)
    kmv_bands = (
        (8.5, "AAA", 2.0),
        (7.5, "AA+", 3.5),
        (6.8, "AA", 5.5),
        (6.2, "AA-", 8.0),
        (5.6, "A+", 12.0),
        (5.0, "A", 18.0),
        (4.5, "A-", 26.0),
        (4.0, "BBB+", 38.0),
        (3.5, "BBB", 55.0),
        (3.0, "BBB-", 85.0),
        (2.6, "BB+", 135.0),
        (2.2, "BB", 210.0),
        (1.8, "BB-", 320.0),
        (1.4, "B+", 480.0),
        (1.0, "B", 720.0),
        (0.5, "B-", 1050.0),
        (0.0, "CCC+", 1550.0),
        (-0.8, "CCC", 2300.0),
        (-99.0, "CCC-", 3400.0),
    )
    implied, edf_bps = "CCC-", 3400.0
    for min_dd, r_lbl, emp_pd in kmv_bands:
        if dd >= min_dd:
            implied, edf_bps = r_lbl, emp_pd
            break

    return {
        "debt_barrier_m": round(debt_barrier, 1),
        "asset_value_m": round(v_a, 1),
        "asset_vol_ann": round(sigma_a, 4),
        "distance_to_default": round(dd, 2),
        "edf_1y_bps": edf_bps,
        "implied_rating": implied,
    }


def arbitrate_credit_models(
    *,
    sp_anchor: dict[str, Any],
    altman: dict[str, Any],
    merton: dict[str, Any],
    agency: dict[str, Any] | None,
    overlay: dict[str, Any] | None,
    sec_8k: dict[str, Any] | None,
    news: dict[str, Any] | None,
    macro_series: dict[str, Any],
    sector_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine all 4 credit models + decomposed cyclical/secular/policy/LMT/8-K modifiers into an auditable bridge."""
    base_rating = sp_anchor["anchor_rating"]
    base_idx = LADDER_IDX[base_rating]
    merton_idx = LADDER_IDX.get(merton["implied_rating"], base_idx)

    # 1. Market-implied structural nudge (bounded to +/-1 notch unless severe distress DD < 1.5 -> -2)
    merton_gap = base_idx - merton_idx
    if merton["distance_to_default"] < 1.5:
        market_adj = -2
    elif merton_gap <= -3:
        market_adj = -1
    elif merton_gap >= 3 and altman.get("zone") != "DISTRESS":
        market_adj = 1
    else:
        market_adj = 0

    # 2. Altman distress warning cap
    altman_adj = -1 if altman.get("zone") == "DISTRESS" and base_idx < LADDER_IDX["B+"] else 0

    # 3. Decomposed Qualitative & Macro Modifiers (Cyclicality + Secular Trend + Financial Policy / LMT) capped at [-2, +2]
    ov = overlay or {}
    sm = sector_meta or {}
    if "cyclicality_adj" in ov or "secular_trend_adj" in ov or "policy_lmt_adj" in ov:
        cyc_adj = max(-1, min(1, int(ov.get("cyclicality_adj", 0))))
        sec_adj = max(-1, min(1, int(ov.get("secular_trend_adj", 0))))
        pol_adj = max(-1, min(1, int(ov.get("policy_lmt_adj", 0))))
        qual_adj = max(-2, min(2, cyc_adj + sec_adj + pol_adj))
    else:
        raw_qual = max(-2, min(2, int(ov.get("credit_notch_adj", 0))))
        cyc_adj = max(-1, min(1, int(sm.get("cyclicality_adj_default", 0))))
        sec_adj = max(-1, min(1, int(sm.get("secular_adj_default", 0))))
        if raw_qual != 0:
            pol_adj = max(-1, min(1, raw_qual - (cyc_adj + sec_adj)))
            qual_adj = raw_qual
        else:
            pol_adj = 0
            qual_adj = max(-1, min(1, cyc_adj + sec_adj))

    # 4. SEC 8-K Material Event & News Sentiment adjustment
    red_flags = int((sec_8k or {}).get("red_flag_count", 0))
    watch_flags = int((sec_8k or {}).get("watch_count", 0))
    sent_score = float((news or {}).get("sentiment_score", 0.0))
    event_adj = -2 if red_flags > 0 else (-1 if (watch_flags >= 2 and sent_score <= -0.25) else 0)

    total_adj = max(-4, min(3, market_adj + altman_adj + qual_adj + event_adj))
    final_rating = shift_rating(base_rating, total_adj)

    # Agency benchmark comparison
    agency_sp = (agency or {}).get("sp")
    agency_moodys = (agency or {}).get("moodys")
    agency_outlook = (agency or {}).get("outlook", "N/A")
    notch_vs_agency = (LADDER_IDX[agency_sp] - LADDER_IDX[final_rating]) if agency_sp in LADDER_IDX else None

    # Divergence, Confidence Band & Credit Signal Classification
    model_spread = abs(base_idx - merton_idx)
    hitl_divergence = model_spread >= 4 or (notch_vs_agency is not None and abs(notch_vs_agency) >= 3)
    confidence_band = "REVIEW_HITL" if hitl_divergence else ("HIGH" if model_spread <= 2 else "MEDIUM")
    if notch_vs_agency is not None and notch_vs_agency >= 2 and rating_bucket(final_rating) == "IG" and rating_bucket(agency_sp) != "IG":
        signal = "RISING_STAR_CANDIDATE"
    elif notch_vs_agency is not None and notch_vs_agency <= -2 and rating_bucket(agency_sp) == "IG" and rating_bucket(final_rating) != "IG":
        signal = "FALLEN_ANGEL_RISK"
    elif hitl_divergence:
        signal = "MODEL_DIVERGENCE_HITL"
    elif notch_vs_agency is not None and notch_vs_agency >= 2:
        signal = "CONSTRUCTIVE_VS_AGENCY"
    elif notch_vs_agency is not None and notch_vs_agency <= -2:
        signal = "CAUTIOUS_VS_AGENCY"
    else:
        signal = "IN_LINE_WITH_AGENCY"

    bucket = rating_bucket(final_rating)
    oas_key = {"IG": "BAMLC0A0CM", "BB": "BAMLH0A1HYBB", "B": "BAMLH0A2HYB", "CCC": "BAMLH0A3HYC"}[bucket]
    bench_oas_bps = round(float(macro_series.get(oas_key, {}).get("value", 3.5)) * 100.0, 1)
    pd_bps = NOTCH_PD_BPS[final_rating]
    lgd = NOTCH_LGD[final_rating]
    fair_spread_bps = round(pd_bps * lgd + (45.0 if bucket == "IG" else 130.0 if bucket == "BB" else 220.0), 1)

    return {
        "final_rating": final_rating,
        "credit_bucket": bucket,
        "shadow_pd_1y_bps": pd_bps,
        "lgd_assumed": lgd,
        "fair_spread_bps": fair_spread_bps,
        "benchmark_oas_bps": bench_oas_bps,
        "benchmark_oas_series": oas_key,
        "model_a_sp_anchor": sp_anchor,
        "model_b_altman": altman,
        "model_c_merton": merton,
        "model_d_agency": {
            "epistemic": "OBSERVED_AGENCY" if agency_sp else "PENDING",
            "sp": agency_sp,
            "moodys": agency_moodys,
            "outlook": agency_outlook,
            "notch_diff_adam_vs_sp": notch_vs_agency,
        },
        "rating_bridge": {
            "quant_anchor": base_rating,
            "merton_market_adj": market_adj,
            "altman_distress_adj": altman_adj,
            "cyclicality_adj": cyc_adj,
            "secular_trend_adj": sec_adj,
            "policy_lmt_adj": pol_adj,
            "qualitative_overlay_adj": qual_adj,
            "sec_8k_news_adj": event_adj,
            "final_adam_rating": final_rating,
            "confidence_band": confidence_band,
        },
        "arbitration_signal": signal,
        "hitl_divergence_flag": hitl_divergence,
    }
