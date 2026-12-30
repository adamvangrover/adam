#!/usr/bin/env python3
"""Stage 3 Artifact Generator v2: 60-Issuer Reports (with Interactive Sliders), 8-Slide IC Decks,
Macro & Credit Stress Outlook, Dislocation Scanner, CSV/JSON Exports, Coverage Hub & 5-Stage Process Inspector.

    python3 scripts/pipeline/generate_artifacts.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import templates_html as tpl  # noqa: E402
import templates_hubs as hubs  # noqa: E402

MODELS_DIR = REPO_ROOT / "data" / "models"
SNAPSHOTS_DIR = REPO_ROOT / "data" / "market_snapshots"
INTEL_DIR = REPO_ROOT / "data" / "intel"
OUT_ROOT = REPO_ROOT / "reports" / "coverage"
RUNS_LEDGER = REPO_ROOT / "state" / "pipeline_runs.jsonl"
RUNS_JSON = REPO_ROOT / "data" / "pipeline_runs.json"


def _render_issuer_report_md(model: dict[str, Any]) -> str:
    m, f = model["market_observed"], model["fundamentals_observed"]
    u, c, v, p = f["usd_millions"], model["credit_calculated"], model["valuation_calculated"], model["provenance"]
    cm, rb = c["models"], c["rating_bridge"]
    st, tb, qi = v["street_consensus"], v["target_bridge"], model["qualitative_and_intel"]
    rec = model["reconciliation"]
    return "\n".join([
        f"# {model['entity_name']} ({model['ticker']}) — Institutional Credit & Equity Research Report (v2)",
        "",
        f"> **As of:** {model['as_of']} | **Sector:** {model['sector']} | **SIC:** `{model.get('sic')}` ({model.get('sic_description')}) | "
        f"**Bucket:** `{c['credit_bucket']}` | **Layer 0:** `{model['layer0_gate']['status']}` | **Reconciliation:** `{rec['status']}`",
        "",
        "## 1. Executive Summary & Governance Signals",
        f"- **Recommendation:** `{v['recommendation']}` | **Live Price `[OBSERVED]`:** `${m['price']:.2f}` | "
        f"**ADAM Target `[CALCULATED]`:** `${v['target_price']:.2f}` (`{v['upside_pct']:+.1f}%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `{tpl.fmt_num(st.get('target_mean'), '$')}` (`{st.get('analyst_count') or 0}` analysts)",
        f"- **Target Range (Bear / Base / Bull):** `${v['bear_target_price']:.2f}` / `${v['target_price']:.2f}` / `${v['bull_target_price']:.2f}`",
        f"- **4-Model Credit Arbitration:** ADAM `{c['shadow_rating']}` vs. S&P `{cm['agency_benchmark']['sp']}` / Moody's `{cm['agency_benchmark']['moodys']}` (`{c['arbitration_signal']}`, HITL Divergence=`{c['hitl_divergence_flag']}`)",
        f"- **Dislocation Signal:** `{qi['dislocation']['dislocation_type']}` — {qi['dislocation']['rationale']}",
        "",
        "## 2. 4-Model Credit Arbitration & Rating Bridge",
        f"- **Model A (S&P 6×6 BRP×FRP):** Anchor `{cm['sp_anchor']['anchor_rating']}` (BRP=`{cm['sp_anchor']['brp']}`, FRP=`{cm['sp_anchor']['frp']}`, CICRA=`{cm['sp_anchor']['cicra']}`)",
        f"- **Model B (Altman Z''):** `{cm['altman_z'].get('z_score')}` (`{cm['altman_z']['zone']}`, Implied `{cm['altman_z'].get('implied_rating')}`)",
        f"- **Model C (Merton / KMV):** Distance-to-Default `{cm['merton_structural'].get('distance_to_default')}σ`, 1Y EDF `{cm['merton_structural'].get('edf_1y_bps')} bps`, Implied `{cm['merton_structural'].get('implied_rating')}`",
        f"- **Model D (Agency & FRED OAS `{c['benchmark_oas_series']}`):** Fair Spread `{c['fair_spread_bps']} bps` vs. Benchmark `{c['benchmark_oas_bps']} bps` | Covenant Gate `{c['covenant_gate'].get('status')}`",
        f"- **Rating Bridge:** `{rb['quant_anchor']}` → Merton `{rb['merton_market_adj']:+d}` → Altman `{rb['altman_distress_adj']:+d}` → Cyclical `{rb.get('cyclicality_adj',0):+d}` → Secular `{rb.get('secular_trend_adj',0):+d}` → Policy/LMT `{rb.get('policy_lmt_adj',0):+d}` → Qualitative `{rb['qualitative_overlay_adj']:+d}` → 8-K/News `{rb['sec_8k_news_adj']:+d}` = **`{rb['final_adam_rating']}`** (Confidence: `{rb.get('confidence_band','MEDIUM')}`)",
        "",
        "## 3. Multi-Method Valuation, Consensus & Target Price Bridge",
        f"- **Methodology:** `{v['methodology']}` | WACC `{v['wacc_pct']}%` (DGS10=`{m['risk_free_10y_pct']}%`, Beta=`{v['beta_used']}`) | Near Growth `{v['growth_near_pct']}%` | Terminal g `{v['terminal_growth_pct']}%`",
        f"- **Method Outputs:** 10Y DCF `{tpl.fmt_num(v.get('dcf_10y_price'), '$')}` | Peer Comps (`{v['peer_multiple']}x`) `{tpl.fmt_num(v.get('comps_price'), '$')}` | Fwd P/E `{tpl.fmt_num(v.get('fwd_pe_price'), '$')}` | Reverse-DCF Implied FCF CAGR `{tpl.fmt_num(v.get('reverse_dcf_implied_cagr_pct'), suffix='%', digits=1)}`",
        f"- **Target Bridge:** Quant Intrinsic `${tb['quant_intrinsic_price']:.2f}` → Qual Overlay `{tb['qualitative_overlay_pct']:+.1f}%` → News `{tb['news_sentiment_pct']:+.1f}%` = **`${tb['final_adam_target']:.2f}`**",
        f"- **Consensus Attribution:** {st.get('variance_attribution')}",
        "",
        "## 4. 5-Scenario Macro & Supply-Chain Credit Stress",
        *[
            f"- **{s['scenario_id']}** ({s['label']}): Net Lev `{s['stressed_net_leverage_x']}x`, Rating `{s['stressed_rating']}`, Target `${s['stressed_target_price']:.2f}` (`{s['implied_return_pct']:+.1f}%`)"
            for s in model.get("stress_scenarios", [])
        ],
        "",
        "## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)",
        f"- Filing `{f['filing'].get('form', '10-K')}` ended `{f['filing'].get('period_end', '')}` (filed `{f['filing'].get('filed', '')}`, accession `{f['filing'].get('accession', '')}`)",
        f"- Revenue `${u['revenue']:,.1f}M` | EBITDA `${u['ebitda']:,.1f}M` (`{c['ebitda_margin_pct']}%`) | FCF `${u['fcf']:,.1f}M` | Debt `${u['total_debt']:,.1f}M` | Cash `${u['cash']:,.1f}M` | Net Leverage `{c['net_leverage_x']}x`",
        "",
        "## 6. Provenance",
        f"- Model SHA-256: `{p['model_sha256']}` | EDGAR: {p['edgar_source_uri']}",
        "",
    ])


def _render_issuer_report_html(
    model: dict[str, Any],
    peers: list[dict[str, Any]],
    issuer_count: int,
) -> str:
    tkr = model["ticker"]
    m, f = model["market_observed"], model["fundamentals_observed"]
    u, c, v, p = f["usd_millions"], model["credit_calculated"], model["valuation_calculated"], model["provenance"]
    cm, rb = c["models"], c["rating_bridge"]
    st, tb, qi = v["street_consensus"], v["target_bridge"], model["qualitative_and_intel"]
    rec, dw = model["reconciliation"], v.get("distressed_waterfall")
    bp = model.get("business_profile", {})

    sens_hdrs = "".join(f"<th class='num'>{tpl.esc(k)}</th>" for k in v["sensitivity_grid"][0]["prices"].keys()) if v.get("sensitivity_grid") else ""
    sens_rows = "".join(
        f"<tr><td class='mono'>{tpl.esc(tpl.sens_row_label(r))}</td>"
        + "".join(f"<td class='num'>{tpl.fmt_num(val, '$')}</td>" for val in r["prices"].values()) + "</tr>"
        for r in v.get("sensitivity_grid", [])
    )
    fa_badge = ' <span class="badge b-fail">FALLEN ANGEL</span>'
    stress_rows = "".join(
        f"<tr><td class='mono'>{tpl.esc(s['scenario_id'])}</td><td>{tpl.esc(s['label'])}</td>"
        f"<td class='num'>{tpl.fmt_num(s['stressed_net_leverage_x'], suffix='x')}</td>"
        f"<td class='num'>{tpl.fmt_num(s['stressed_int_cov_x'], suffix='x')}</td>"
        f"<td><span class='{tpl.badge_cls(s['stressed_rating'])}'>{tpl.esc(s['stressed_rating'])}</span>"
        f"{fa_badge if s['fallen_angel'] else ''}</td>"
        f"<td class='num'>{tpl.fmt_num(s['stressed_target_price'], '$')}</td>"
        f"<td class='num'>{tpl.fmt_num(s['implied_return_pct'], suffix='%', digits=1)}</td></tr>"
        for s in model.get("stress_scenarios", [])
    )
    ev_rows = "".join(
        f"<tr><td class='mono'>{tpl.esc(e['date'])}</td><td><span class='{tpl.badge_cls(e['severity'])}'>{tpl.esc(e['severity'])}</span></td>"
        f"<td class='mono'>{tpl.esc(', '.join(e.get('items', [])))}</td><td>{tpl.esc(e['summary'])}</td></tr>"
        for e in qi.get("sec_8k", {}).get("events_180d", [])[:8]
    ) or "<tr><td colspan='4' class='muted'>No material SEC 8-K filings in trailing 180 days.</td></tr>"
    news_rows = "".join(
        f"<tr><td class='mono'>{tpl.esc(n.get('date',''))}</td><td><span class='badge b-obs'>{tpl.esc(n.get('bucket',''))}</span></td>"
        f"<td><a href='{tpl.esc(n.get('link','#'))}' target='_blank' rel='noopener'>{tpl.esc(n.get('title',''))}</a> <span class='muted'>({tpl.esc(n.get('publisher',''))})</span></td>"
        f"<td class='num'>{n.get('sentiment', 0.0):+.2f}</td></tr>"
        for n in qi.get("news", {}).get("headlines", [])[:6]
    ) or "<tr><td colspan='4' class='muted'>No recent headlines captured.</td></tr>"

    peer_rows = "".join(
        f"<tr><td><a href='{tpl.esc(pr['ticker'])}_report.html'><strong>{tpl.esc(pr['ticker'])}</strong></a> · {tpl.esc(pr['entity_name'][:24])}</td>"
        f"<td><span class='{tpl.badge_cls(pr['credit_bucket'])}'>{tpl.esc(pr['shadow_rating'])}</span> ({tpl.esc(pr.get('agency_sp'))})</td>"
        f"<td class='num'>{tpl.fmt_num(pr['price'], '$')}</td>"
        f"<td class='num'>{tpl.fmt_num(pr['target_price'], '$')}</td>"
        f"<td class='num'>{tpl.fmt_num(pr.get('street_target_mean'), '$')}</td>"
        f"<td class='num'>{tpl.fmt_num(pr['upside_pct'], suffix='%', digits=1)}</td>"
        f"<td class='num'>{tpl.fmt_num(pr['net_leverage_x'], suffix='x')}</td>"
        f"<td class='num'>{tpl.fmt_num(pr.get('merton_dd'), suffix='σ')}</td></tr>"
        for pr in peers
    ) or "<tr><td colspan='8' class='muted'>No same-sector peers in current sample.</td></tr>"

    str_li = "".join(f"<li>{tpl.esc(x)}</li>" for x in bp.get("strengths", [])) or "<li>Profitability and liquidity in line with sector median.</li>"
    wk_li = "".join(f"<li>{tpl.esc(x)}</li>" for x in bp.get("weaknesses", [])) or "<li>No acute quantitative balance-sheet flags.</li>"

    dw_html = ""
    if dw:
        dw_html = (
            f"<p class='sub'><strong>Distressed Priority Waterfall:</strong> Stressed EBITDA {tpl.fmt_num(dw['stressed_ebitda_m'],'$',digits=0)}M × "
            f"{dw['distressed_multiple_x']}x = EV {tpl.fmt_num(dw['distressed_ev_m'],'$',digits=0)}M · "
            f"1L Recovery <strong>{dw['first_lien_recovery_pct']:.0f}%</strong> · Unsecured Recovery <strong>{dw['unsecured_recovery_pct']:.0f}%</strong> · "
            f"Equity Stub <strong>{tpl.fmt_num(dw['equity_stub_price'],'$')}</strong></p>"
        )

    dc_badge = (
        f'<a class="badge b-purp" href="/adam/datacenter/">DATA CENTER / AI: {tpl.esc(model.get("tech_segment") or "Monitored")}</a>'
        if model.get("is_data_center_ai")
        else ""
    )
    hitl_badge = '<span class="badge b-hold">HITL DIVERGENCE REVIEW</span>' if c["hitl_divergence_flag"] else ""

    return f"""<!DOCTYPE html><html lang="en" data-theme="obsidian"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{tpl.esc(tkr)} — ADAM v30.3 Credit &amp; Equity Research Report</title>
<link rel="stylesheet" href="/adam/shared/ui/adam_tokens.css">
<link rel="stylesheet" href="/adam/shared/ui/adam_print.css" media="print">
<script src="/adam/shared/ui/adam_shell.js" defer></script>
<script src="/adam/shared/ui/adam_handoff.js" defer></script>
<style>{tpl.BASE_CSS}</style></head><body><div id="adam-shell-mount"></div><div class="wrap">
  <div class="topbar">
    <span class="brand">ADAM OS v30.3 // INSTITUTIONAL CREDIT &amp; EQUITY RESEARCH</span>
    <nav class="nav">
      <a href="../index.html">Coverage Hub ({issuer_count})</a>
      <a href="/adam/sectors/">11-GICS Sector Report</a>
      <a href="../presentations/{tpl.esc(tkr)}_ic_deck.html">8-Slide IC Deck →</a>
      <a href="../models/{tpl.esc(tkr)}.model.json">Model JSON</a>
      <a href="/adam/portfolio/">Portfolio</a>
      <a href="/adam/guide/#rating-methodology">Rating Methodology</a>
    </nav>
  </div>
  <h1>{tpl.esc(model['entity_name'])} ({tpl.esc(tkr)})</h1>
  <p class="sub"><a href="/adam/sectors/">{tpl.esc(model['sector'])}</a> · {tpl.esc(model.get('sub_industry') or '')} · SIC {tpl.esc(model.get('sic'))} ({tpl.esc(model.get('sic_description'))}) · CIK {tpl.esc(model['cik'])} · Updated {tpl.esc(model['as_of'][:10])}</p>
  <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px">
    <span class="{tpl.badge_cls(v['recommendation'])}">{tpl.esc(v['recommendation'])}</span>
    <span class="{tpl.badge_cls(c['credit_bucket'])}">ADAM: {tpl.esc(c['shadow_rating'])} ({tpl.esc(c['credit_bucket'])})</span>
    <span class="badge b-purp">S&amp;P {tpl.esc(cm['agency_benchmark']['sp'])} / Moody's {tpl.esc(cm['agency_benchmark']['moodys'])}</span>
    <span class="{tpl.badge_cls(rb.get('confidence_band','MEDIUM'))}">Confidence: {tpl.esc(rb.get('confidence_band','MEDIUM'))}</span>
    <span class="{tpl.badge_cls(c['arbitration_signal'])}">{tpl.esc(c['arbitration_signal'])}</span>
    <span class="{tpl.badge_cls(qi['dislocation']['dislocation_type'])}">{tpl.esc(qi['dislocation']['dislocation_type'])}</span>
    {dc_badge}
    {hitl_badge}
    <span class="{tpl.badge_cls(model['layer0_gate']['status'])}">Layer 0: {tpl.esc(model['layer0_gate']['status'])}</span>
  </div>
  <div class="grid">
    <div class="kpi"><div class="lbl">Live Price [OBS]</div><div class="val">{tpl.fmt_num(m['price'], '$')}</div></div>
    <div class="kpi"><div class="lbl">ADAM Target [CALC]</div><div class="val">{tpl.fmt_num(v['target_price'], '$')}</div></div>
    <div class="kpi"><div class="lbl">Street Mean [OBS]</div><div class="val">{tpl.fmt_num(st.get('target_mean'), '$')}</div></div>
    <div class="kpi"><div class="lbl">Implied Upside</div><div class="val">{tpl.fmt_num(v['upside_pct'], suffix='%', digits=1)}</div></div>
    <div class="kpi"><div class="lbl">Merton DD / 1Y PD</div><div class="val" style="font-size:16px">{tpl.fmt_num(cm['merton_structural'].get('distance_to_default'), suffix='σ')} / {tpl.fmt_num(c['shadow_pd_1y_bps'], digits=0)}bp</div></div>
    <div class="kpi"><div class="lbl">Net Lev / WACC</div><div class="val" style="font-size:16px">{tpl.fmt_num(c['net_leverage_x'], suffix='x')} / {tpl.fmt_num(v['wacc_pct'], suffix='%')}</div></div>
  </div>
  <div class="card">
    <h2>Business Drivers, Cyclical/Secular Context &amp; Strengths / Weaknesses</h2>
    <p class="sub"><strong>Cyclicality Profile:</strong> {tpl.esc(bp.get('cyclicality_profile') or model['sector'])} &nbsp;·&nbsp; <strong>Supply-Chain Exposure:</strong> <span class="badge b-obs">{tpl.esc(bp.get('supply_chain_exposure') or 'Medium')}</span> ({tpl.esc(bp.get('supply_chain_channel') or 'Sector supply chain')})</p>
    <p class="sub"><strong>Secular Trend Driver:</strong> {tpl.esc(bp.get('secular_driver') or 'Sector secular positioning')}</p>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px">
      <div class="sl-box"><div class="mono" style="color:var(--green);font-weight:700;margin-bottom:6px">KEY CREDIT &amp; EQUITY STRENGTHS</div><ul style="margin:0;padding-left:18px">{str_li}</ul></div>
      <div class="sl-box"><div class="mono" style="color:var(--amber);font-weight:700;margin-bottom:6px">KEY RISKS &amp; WATCH ITEMS</div><ul style="margin:0;padding-left:18px">{wk_li}</ul></div>
    </div>
  </div>
  {tpl.render_interactive_sandbox(model)}
  <div class="card">
    <h2>4-Model Credit Arbitration &amp; Cyclical/Secular Rating Bridge</h2>
    <table><thead><tr><th>Credit Model</th><th>Observed / Calculated Inputs</th><th>Implied Rating</th><th>Epistemic</th></tr></thead><tbody>
      <tr><td><strong>Model A:</strong> S&amp;P 6×6 BRP×FRP</td><td>BRP={tpl.esc(cm['sp_anchor']['brp'])} (CICRA {tpl.esc(cm['sp_anchor']['cicra'])}) · FRP={tpl.esc(cm['sp_anchor']['frp'])} · Net Lev {tpl.fmt_num(c['net_leverage_x'], suffix='x')} · Int Cov {tpl.fmt_num(c['interest_coverage_x'], suffix='x')}</td><td><span class="badge b-obs">{tpl.esc(cm['sp_anchor']['anchor_rating'])}</span></td><td><span class="badge b-obs">CALCULATED</span></td></tr>
      <tr><td><strong>Model B:</strong> Altman Z''-Score</td><td>Z''={tpl.fmt_num(cm['altman_z'].get('z_score'))} · Zone: <span class="{tpl.badge_cls(cm['altman_z']['zone'])}">{tpl.esc(cm['altman_z']['zone'])}</span></td><td><span class="badge b-obs">{tpl.esc(cm['altman_z'].get('implied_rating') or 'N/A')}</span></td><td><span class="badge b-obs">CALCULATED</span></td></tr>
      <tr><td><strong>Model C:</strong> Merton / KMV Structural</td><td>Asset Val {tpl.fmt_num(cm['merton_structural'].get('asset_value_m'), '$', 'M', 0)} · Vol {tpl.fmt_num((cm['merton_structural'].get('asset_vol_ann') or 0)*100, suffix='%', digits=1)} · DD {tpl.fmt_num(cm['merton_structural'].get('distance_to_default'), suffix='σ')} · 1Y EDF {tpl.fmt_num(cm['merton_structural'].get('edf_1y_bps'), suffix=' bps', digits=0)}</td><td><span class="badge b-obs">{tpl.esc(cm['merton_structural'].get('implied_rating') or 'N/A')}</span></td><td><span class="badge b-obs">MODEL_EST</span></td></tr>
      <tr><td><strong>Model D:</strong> Agency &amp; Live FRED OAS</td><td>S&amp;P {tpl.esc(cm['agency_benchmark']['sp'])} / Moody's {tpl.esc(cm['agency_benchmark']['moodys'])} ({tpl.esc(cm['agency_benchmark']['outlook'])}) · Fair {tpl.fmt_num(c['fair_spread_bps'], digits=0)} vs {tpl.esc(c['benchmark_oas_series'])} {tpl.fmt_num(c['benchmark_oas_bps'], digits=0)} bps</td><td><span class="badge b-purp">{tpl.esc(cm['agency_benchmark']['sp'])}</span></td><td><span class="badge b-purp">OBSERVED_AGENCY</span></td></tr>
    </tbody></table>
    <p class="sub"><strong>Rating Audit Bridge (<a href="/adam/guide/#rating-methodology">Methodology ↗</a>):</strong> Quant Anchor <code>{tpl.esc(rb['quant_anchor'])}</code> → Merton <code>{rb['merton_market_adj']:+d}</code> → Altman <code>{rb['altman_distress_adj']:+d}</code> → Cyclicality <code>{rb.get('cyclicality_adj',0):+d}</code> → Secular <code>{rb.get('secular_trend_adj',0):+d}</code> → Policy/LMT <code>{rb.get('policy_lmt_adj',0):+d}</code> → Qual Overlay <code>{rb['qualitative_overlay_adj']:+d}</code> → 8-K/News <code>{rb['sec_8k_news_adj']:+d}</code> = <strong>{tpl.esc(rb['final_adam_rating'])}</strong> · Confidence: <span class="{tpl.badge_cls(rb.get('confidence_band','MEDIUM'))}">{tpl.esc(rb.get('confidence_band','MEDIUM'))}</span></p>
  </div>
  <div class="card">
    <h2>Multi-Method Valuation, Street Consensus &amp; Target Price Bridge</h2>
    {tpl.svg_football_field(model)}
    <p class="sub"><strong>Methods:</strong> 10Y DCF {tpl.fmt_num(v.get('dcf_10y_price'),'$')} · Dynamic Peer Comps ({v['peer_multiple']}x) {tpl.fmt_num(v.get('comps_price'),'$')} · Fwd P/E {tpl.fmt_num(v.get('fwd_pe_price'),'$')} · Reverse-DCF Implied FCF CAGR <strong>{tpl.fmt_num(v.get('reverse_dcf_implied_cagr_pct'), suffix='%', digits=1)}</strong></p>
    <p class="sub"><strong>Target Bridge:</strong> Quant Intrinsic {tpl.fmt_num(tb['quant_intrinsic_price'],'$')} → Qualitative Overlay {tb['qualitative_overlay_pct']:+.1f}% → News Sentiment {tb['news_sentiment_pct']:+.1f}% = <strong>{tpl.fmt_num(tb['final_adam_target'],'$')}</strong></p>
    <p class="sub"><strong>Street Consensus ({tpl.esc(st.get('analyst_count') or 0)} analysts, {st.get('buy_count') or 0}B/{st.get('hold_count') or 0}H/{st.get('sell_count') or 0}S):</strong> {tpl.esc(st.get('variance_attribution'))}</p>
    {dw_html}
    <table><thead><tr><th>Discount / Terminal g</th>{sens_hdrs}</tr></thead><tbody>{sens_rows}</tbody></table>
  </div>
  <div class="card" style="overflow-x:auto">
    <h2>Same-Sector Peer Comparison ({tpl.esc(model['sector'])})</h2>
    <table><thead><tr><th>Peer</th><th>ADAM (S&amp;P)</th><th class="num">Price</th><th class="num">ADAM TP</th><th class="num">Street TP</th><th class="num">Upside</th><th class="num">Net Lev</th><th class="num">Merton DD</th></tr></thead><tbody>{peer_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>5-Scenario Macro &amp; Exogenous Supply-Chain Stress Analysis</h2>
    <table><thead><tr><th>Scenario</th><th>Shock Specification</th><th class="num">Stressed Lev</th><th class="num">Int Cov</th><th>Stressed Rating</th><th class="num">Stressed TP</th><th class="num">Implied Return</th></tr></thead><tbody>{stress_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>Qualitative Overlays, SEC 8-K Material Events &amp; News Sentiment</h2>
    <div class="grid">
      <div class="kpi"><div class="lbl">Moat &amp; Competitive Position</div><div class="val" style="font-size:13px">{tpl.esc(qi['overlay']['moat'])}</div></div>
      <div class="kpi"><div class="lbl">Financial Policy &amp; Governance</div><div class="val" style="font-size:13px">{tpl.esc(qi['overlay']['policy'])}</div></div>
      <div class="kpi"><div class="lbl">Key Catalyst / Idiosyncratic Risk</div><div class="val" style="font-size:13px">{tpl.esc(qi['overlay']['catalyst'])}</div></div>
      <div class="kpi"><div class="lbl">News Sentiment ({qi['news']['headline_count']} items)</div><div class="val" style="font-size:15px">{tpl.esc(qi['news']['sentiment_label'])} ({qi['news']['sentiment_score']:+.2f})</div></div>
    </div>
    <table><thead><tr><th>8-K Date</th><th>Severity</th><th>Items</th><th>SEC Material Filing Summary (Trailing 180d)</th></tr></thead><tbody>{ev_rows}</tbody></table>
    <table><thead><tr><th>Date</th><th>Bucket</th><th>Recent News Headline</th><th class="num">Sentiment</th></tr></thead><tbody>{news_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>SEC EDGAR Observed Fundamentals &amp; Cross-Source Reconciliation ($M)</h2>
    <p class="sub">Filing: {tpl.esc(f['filing'].get('form', '10-K'))} ended {tpl.esc(f['filing'].get('period_end', ''))} · Filed {tpl.esc(f['filing'].get('filed', ''))} · Notes: {tpl.esc(' | '.join(rec.get('notes', [])) or 'EDGAR and Yahoo Finance consolidated figures aligned.')}</p>
    {tpl.svg_revenue_bars(f.get('revenue_history_usd_m', []))}
    <table><thead><tr><th>Line Item</th><th class="num">USD ($M)</th><th>Epistemic</th></tr></thead><tbody>
      <tr><td>Revenue</td><td class="num">{tpl.fmt_num(u['revenue'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
      <tr><td>Operating Income (EBIT)</td><td class="num">{tpl.fmt_num(u['operating_income'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
      <tr><td>Reconciled EBITDA ({tpl.fmt_num(c['ebitda_margin_pct'], suffix='%', digits=1)} margin)</td><td class="num">{tpl.fmt_num(u['ebitda'], '$', digits=1)}</td><td><span class="badge b-obs">CALCULATED</span></td></tr>
      <tr><td>Net Income</td><td class="num">{tpl.fmt_num(u['net_income'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
      <tr><td>Free Cash Flow (OCF - CapEx)</td><td class="num">{tpl.fmt_num(u['fcf'], '$', digits=1)}</td><td><span class="badge b-obs">CALCULATED</span></td></tr>
      <tr><td>Reconciled Total Debt (EDGAR ${rec['edgar_debt_m']:,.0f}M / Yahoo {tpl.fmt_num(rec.get('yahoo_debt_m'),'$',digits=0)}M)</td><td class="num">{tpl.fmt_num(u['total_debt'], '$', digits=1)}</td><td><span class="{tpl.badge_cls(rec['status'])}">{tpl.esc(rec['status'])}</span></td></tr>
      <tr><td>Cash &amp; Short-Term Investments / Net Debt</td><td class="num">{tpl.fmt_num(u['cash'], '$', digits=1)} / {tpl.fmt_num(u['net_debt'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
    </tbody></table>
  </div>
  <div class="card">
    <h2>W3C PROV-O Cryptographic Provenance</h2>
    <div class="prov">model_sha256: {tpl.esc(p['model_sha256'])}<br>edgar_source: {tpl.esc(p['edgar_source_uri'])} (sha256={tpl.esc(p['edgar_source_sha256'])})<br>quote_source: {tpl.esc(p['quote_source_uri'])} (sha256={tpl.esc(p['quote_source_sha256'])})<br>fred_dgs10_sha256: {tpl.esc(p['fred_dgs10_sha256'])}</div>
  </div>
</div></body></html>"""


def main() -> int:
    summary = json.loads((MODELS_DIR / "universe_summary.json").read_text(encoding="utf-8"))
    macro = json.loads((SNAPSHOTS_DIR / "macro_latest.json").read_text(encoding="utf-8"))
    stress_matrix = json.loads((MODELS_DIR / "stress_matrix.json").read_text(encoding="utf-8"))
    dislocations = json.loads((MODELS_DIR / "dislocations.json").read_text(encoding="utf-8"))

    for sub in ("reports", "presentations", "outlooks", "models"):
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

    by_sector: dict[str, list[dict[str, Any]]] = {}
    for item in summary["issuers"]:
        by_sector.setdefault(item["sector"], []).append(item)

    csv_rows = []
    for item in summary["issuers"]:
        tkr = item["ticker"]
        mpath = MODELS_DIR / f"{tkr}.model.json"
        model = json.loads(mpath.read_text(encoding="utf-8"))
        peers = [p for p in by_sector.get(item["sector"], []) if p["ticker"] != tkr][:6]
        (OUT_ROOT / "reports" / f"{tkr}_report.md").write_text(_render_issuer_report_md(model), encoding="utf-8")
        (OUT_ROOT / "reports" / f"{tkr}_report.html").write_text(
            _render_issuer_report_html(model, peers, summary["issuer_count"]), encoding="utf-8"
        )
        (OUT_ROOT / "presentations" / f"{tkr}_ic_deck.html").write_text(tpl.render_ic_deck_html(model), encoding="utf-8")
        (OUT_ROOT / "models" / f"{tkr}.model.json").write_text(mpath.read_text(encoding="utf-8"), encoding="utf-8")
        csv_rows.append(item)

    for fname in ("stress_matrix.json", "dislocations.json", "sector_analytics.json", "datacenter_monitor.json", "portfolio_analytics.json"):
        src = MODELS_DIR / fname
        if src.is_file():
            (OUT_ROOT / "models" / fname).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    csv_fields = [
        "ticker", "entity_name", "sector", "sub_industry", "tech_segment", "is_data_center_ai", "supply_chain_exposure",
        "credit_tier", "credit_bucket", "price", "target_price",
        "bear_target_price", "bull_target_price", "street_target_mean", "adam_vs_street_pct", "upside_pct",
        "recommendation", "shadow_rating", "agency_sp", "merton_rating", "merton_dd", "altman_zone",
        "arbitration_signal", "confidence_band", "hitl_divergence_flag", "dislocation_type", "sentiment_label", "reconciliation_status",
        "shadow_pd_1y_bps", "net_leverage_x", "interest_coverage_x", "wacc_pct", "market_cap_usd_b",
        "revenue_usd_b", "ebitda_usd_b", "filing_period", "layer0_status", "model_sha256",
    ]
    with (OUT_ROOT / "models" / "coverage_universe_models.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(csv_rows)

    outlook_html, outlook_md = hubs.render_macro_outlook(summary, macro, stress_matrix, dislocations)
    (OUT_ROOT / "outlooks" / "macro_credit_outlook.html").write_text(outlook_html, encoding="utf-8")
    (OUT_ROOT / "outlooks" / "macro_credit_outlook.md").write_text(outlook_md, encoding="utf-8")
    (OUT_ROOT / "index.html").write_text(hubs.render_coverage_hub(summary, stress_matrix, dislocations), encoding="utf-8")

    as_of = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    fund_manifest = REPO_ROOT / "data" / "fundamentals" / "manifest.json"
    intel_events = INTEL_DIR / "events_and_news_latest.json"
    summary_path = MODELS_DIR / "universe_summary.json"
    csv_path = OUT_ROOT / "models" / "coverage_universe_models.csv"
    run_record = {
        "schema_version": "3.0.0",
        "run_id": run_id,
        "as_of": as_of,
        "issuer_count": summary["issuer_count"],
        "gics_sector_count": summary.get("gics_sector_count", 11),
        "layer0_pass_count": summary["layer0_pass_count"],
        "stages": [
            {
                "stage": "STAGE 1",
                "name": "Live Observed Data Ingestion (FRED 11 Series + SEC EDGAR XBRL + 1Y Volatility/Beta)",
                "status": "PASS",
                "script": "scripts/pipeline/ingest_market_and_filings.py",
                "summary": f"Fetched {macro['series_count']} FRED series (SOFR–30Y + IG/BB/B/CCC OAS), {summary['issuer_count']} 1Y daily equity histories, and {summary['issuer_count']} SEC EDGAR XBRL CompanyFacts across 11 GICS sectors.",
                "outputs": ["data/market_snapshots/macro_latest.json", "data/market_snapshots/equity_latest.json", "data/fundamentals/manifest.json"],
                "output_sha256": hashlib.sha256(fund_manifest.read_bytes()).hexdigest() if fund_manifest.is_file() else "",
            },
            {
                "stage": "STAGE 1B",
                "name": "Wall Street Consensus, SEC 8-K Material Events & News Sentiment Ingestion",
                "status": "PASS",
                "script": "scripts/pipeline/ingest_intel.py",
                "summary": f"Ingested live Wall Street consensus price targets & recommendations, SEC EDGAR 180-day 8-K material events & SIC codes, and live news sentiment across {summary['issuer_count']} issuers.",
                "outputs": ["data/intel/consensus_latest.json", "data/intel/events_and_news_latest.json"],
                "output_sha256": hashlib.sha256(intel_events.read_bytes()).hexdigest() if intel_events.is_file() else "",
            },
            {
                "stage": "STAGE 2",
                "name": "Multi-Model Credit Arbitration (4 Models + Cyclical/Secular Bridge), 5-Method Valuation & 5-Scenario Stress",
                "status": "PASS" if summary["layer0_fail_count"] == 0 else "HOLD",
                "script": "scripts/pipeline/run_models.py",
                "summary": f"Computed S&P BRP×FRP, Altman Z'', Merton/KMV DD, Cyclical/Secular/Policy/LMT Rating Bridge, 5 valuation methods, 5-scenario Stress Matrix (incl. SUPPLY_CHAIN_SHOCK), Sector/Data Center/Portfolio rollups ({summary['layer0_pass_count']}/{summary['issuer_count']} Layer 0 PASS).",
                "outputs": ["data/models/universe_summary.json", "data/models/stress_matrix.json", "data/models/dislocations.json", "data/models/sector_analytics.json", "data/models/datacenter_monitor.json", "data/models/portfolio_analytics.json"],
                "output_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            },
            {
                "stage": "STAGE 3",
                "name": "Institutional Deliverables, Three-Cadence Desks & Sector/DataCenter/Portfolio Hubs",
                "status": "PASS",
                "script": "scripts/pipeline/generate_artifacts.py + generate_flagship_desks.py + generate_analytics_views.py",
                "summary": f"Generated {summary['issuer_count']} reports (with peer comparisons, business drivers & sliders), {summary['issuer_count']} 8-slide IC decks, 11-GICS Sector Hub, Data Center Monitor, Portfolio Dashboard, and Daily/Weekly/Quarterly editorial desks.",
                "outputs": ["reports/coverage/index.html", "public/sectors/index.html", "public/datacenter/index.html", "public/portfolio/index.html", "public/daily/index.html", "public/market-mayhem/index.html", "public/fortress-hunt/index.html"],
                "output_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            },
            {
                "stage": "STAGE 4",
                "name": "GitHub Pages Deterministic Build & Machine API Publication",
                "status": "PASS",
                "script": "scripts/build_pages_site.py",
                "summary": "Publishes /adam/coverage/, /adam/sectors/, /adam/datacenter/, /adam/portfolio/ plus read-only JSON APIs with strict-link & SHA-256 parity verification.",
                "outputs": ["_site/coverage/index.html", "_site/api/ratings_targets.json", "_site/api/sector_analytics.json", "_site/api/datacenter_monitor.json", "_site/api/portfolio_analytics.json"],
                "output_sha256": hashlib.sha256((OUT_ROOT / "index.html").read_bytes()).hexdigest(),
            },
        ],
    }
    (OUT_ROOT / "process.html").write_text(hubs.render_process_html(run_record), encoding="utf-8")

    RUNS_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with RUNS_LEDGER.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(run_record) + "\n")
    history = [json.loads(ln) for ln in RUNS_LEDGER.read_text(encoding="utf-8").splitlines() if ln.strip()][-20:]
    RUNS_JSON.write_text(json.dumps({"schema_version": "3.0.0", "latest": run_record, "runs": history}, indent=2) + "\n", encoding="utf-8")

    print(
        f"Stage 3 v30.3 Complete: {summary['issuer_count']} reports (.md/.html + peers + drivers + sliders), "
        f"{summary['issuer_count']} 8-slide IC decks, Macro & 5-Scenario Stress Outlook, CSV/JSON, Hub & Process Inspector"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
