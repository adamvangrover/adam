#!/usr/bin/env python3
"""Stage 3C Institutional Analytics Views:
  1. public/sectors/index.html      (11-GICS Sector & Industry Analytics, Heatmaps, Cyclical vs. Secular Positioning)
  2. public/datacenter/index.html   (Tech Sector Filter & Data Center / AI Infrastructure Monitor — Power, CapEx, SPV/Lease, GPU Supply Chain)
  3. public/portfolio/index.html    (Portfolio Strengths & Weaknesses, 6-Band Rating Concentration, Tail-Risk Clusters & 5-Scenario Impact)

    python3 scripts/pipeline/generate_analytics_views.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import templates_html as tpl  # noqa: E402

MODELS_DIR = REPO_ROOT / "data" / "models"
PUBLIC_DIR = REPO_ROOT / "public"


def _head(title: str) -> str:
    return f"""<!DOCTYPE html><html lang="en" data-theme="obsidian"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{tpl.esc(title)}</title>
<link rel="stylesheet" href="../../shared/ui/adam_tokens.css">
<link rel="stylesheet" href="../../shared/ui/adam_print.css" media="print">
<script src="../../shared/ui/adam_shell.js" defer></script>
<script src="../../shared/ui/adam_handoff.js" defer></script>
<style>{tpl.BASE_CSS}</style></head><body><div id="adam-shell-mount"></div><main id="main-content" class="wrap">"""


def _render_sectors_page(sec_data: dict[str, Any]) -> str:
    secs = sec_data["sectors"]
    rows = []
    cards = []
    for s in secs:
        sid = s["short_code"].lower()
        cyc_tag = "DEFENSIVE (+1)" if s["cyclicality_adj_default"] > 0 else ("CYCLICAL (-1)" if s["cyclicality_adj_default"] < 0 else "NEUTRAL (0)")
        sec_tag = "TAILWIND (+1)" if s["secular_adj_default"] > 0 else ("HEADWIND (-1)" if s["secular_adj_default"] < 0 else "BALANCED (0)")
        rows.append(
            f"<tr><td><a href='#sec-{tpl.esc(sid)}'><strong>{tpl.esc(s['sector'])}</strong></a></td>"
            f"<td class='num'>{s['issuer_count']} ({s['ig_count']} IG / {s['hy_count']} HY)</td>"
            f"<td class='num'>{tpl.fmt_num(s['total_mkt_cap_usd_b'], '$', 'B', 0)}</td>"
            f"<td class='num'>{tpl.fmt_num(s['avg_net_leverage_x'], suffix='x')}</td>"
            f"<td class='num'>{tpl.fmt_num(s['avg_ebitda_margin_pct'], suffix='%', digits=1)}</td>"
            f"<td class='num'>{tpl.fmt_num(s['avg_merton_dd'], suffix='σ')}</td>"
            f"<td class='num'>{tpl.fmt_num(s['avg_upside_pct'], suffix='%', digits=1)}</td>"
            f"<td><span class='badge b-obs'>{cyc_tag}</span></td>"
            f"<td><a href='/adam/coverage/reports/{tpl.esc(s['top_upside_ticker'])}_report.html'>{tpl.esc(s['top_upside_ticker'])}</a> / "
            f"<a href='/adam/coverage/reports/{tpl.esc(s['most_stressed_ticker'])}_report.html'>{tpl.esc(s['most_stressed_ticker'])}</a></td></tr>"
        )
        tkr_links = " · ".join(
            f"<a href='/adam/coverage/reports/{tpl.esc(t)}_report.html'>{tpl.esc(t)}</a>" for t in s["tickers"]
        )
        cards.append(
            f"<section class='card' id='sec-{tpl.esc(sid)}'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px'>"
            f"<h2 style='margin:0;border:none;padding:0'>{tpl.esc(s['sector'])} ({s['issuer_count']} Issuers · ${s['total_mkt_cap_usd_b']:,.0f}B Mkt Cap)</h2>"
            f"<div style='display:flex;gap:6px'><span class='badge b-obs'>Cyclicality: {cyc_tag}</span><span class='badge b-purp'>Secular: {sec_tag}</span></div></div>"
            f"<p class='sub' style='margin-top:8px'><strong>Secular Driver:</strong> {tpl.esc(s['secular_driver'])}</p>"
            f"<p class='sub'><strong>Supply Chain &amp; Macro Transmission:</strong> {tpl.esc(s['supply_chain_channel'])} · {tpl.esc(s['macro_sensitivity'])}</p>"
            f"<p class='sub'><strong>Credit Drivers:</strong> {tpl.esc(' | '.join(s['credit_drivers']))} &nbsp;·&nbsp; <strong>Equity Drivers:</strong> {tpl.esc(' | '.join(s['equity_drivers']))}</p>"
            f"<p class='mono' style='margin:6px 0 0'><strong>Covered Issuers:</strong> {tkr_links}</p></section>"
        )

    # Inline SVG Dispersion Heatmap Bar Chart across all 11 GICS Sectors
    max_cap = max((s["total_mkt_cap_usd_b"] for s in secs), default=1000.0) or 1000.0
    svg_bars = "".join(
        f"<text x='8' y='{24 + i * 24}' fill='var(--muted)' font-size='10.5' font-family='monospace'>{tpl.esc(s['sector'][:22])}</text>"
        f"<rect x='185' y='{12 + i * 24}' width='{max(6, (s['total_mkt_cap_usd_b']/max_cap)*360):.1f}' height='14' rx='3' fill='var(--accent)' opacity='0.82'/>"
        f"<text x='{192 + max(6, (s['total_mkt_cap_usd_b']/max_cap)*360):.1f}' y='{23 + i * 24}' fill='var(--text)' font-size='10' font-family='monospace'>${s['total_mkt_cap_usd_b']:,.0f}B · Lev {tpl.fmt_num(s['avg_net_leverage_x'], suffix='x')} · Ups {s['avg_upside_pct']:+.1f}%</text>"
        for i, s in enumerate(secs)
    )
    svg_h = 24 + len(secs) * 24
    chart_svg = (
        f"<svg viewBox='0 0 760 {svg_h}' width='100%' role='img' aria-label='11 GICS Sectors Market Cap and Leverage Heatmap'>"
        f"<rect width='760' height='{svg_h}' rx='8' fill='var(--panel2)' stroke='var(--border)'/>{svg_bars}</svg>"
    )

    return _head("ADAM OS v30.3 — 11-GICS Sector & Industry Analytics") + f"""
  <div class="brand">ADAM OS v30.3 // 11-GICS SECTOR &amp; INDUSTRY ANALYTICS</div>
  <h1>11-GICS Sector Heatmap, Dispersion &amp; Cyclical/Secular Matrix</h1>
  <p class="sub">Stratified coverage across all {sec_data['sector_count']} official GICS sectors · Every sector feeds cyclicality &amp; secular rating-bridge defaults and supply-chain stress transmission · Updated {tpl.esc(sec_data['as_of'][:10])}</p>
  <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px">
    <a class="btn" href="/adam/coverage/index.html">Coverage Hub (122)</a>
    <a class="btn" href="/adam/datacenter/">Data Center &amp; AI Monitor</a>
    <a class="btn" href="/adam/portfolio/">Portfolio Analytics</a>
    <a class="btn" href="/adam/api/sector_analytics.json">Sector API JSON</a>
    <button class="btn" type="button" onclick="window.AdamHandoff&&window.AdamHandoff.open()">Handoff Sector Brief ↗</button>
  </div>
  <div class="card"><h2>Cross-Sector Scale, Leverage &amp; Valuation Dispersion</h2>{chart_svg}</div>
  <div class="card" style="overflow-x:auto">
    <h2>All 11 GICS Sectors Comparative Table</h2>
    <table><thead><tr>
      <th>GICS Sector</th><th class="num">Coverage (IG/HY)</th><th class="num">Mkt Cap</th>
      <th class="num">Avg Net Lev</th><th class="num">Avg Margin</th><th class="num">Avg DD</th>
      <th class="num">Avg Upside</th><th>Cyclicality</th><th>Top Upside / Most Stressed</th>
    </tr></thead><tbody>{''.join(rows)}</tbody></table>
  </div>
  {''.join(cards)}
</main></body></html>"""


def _render_datacenter_page(dc_data: dict[str, Any]) -> str:
    issuers = dc_data["issuers"]
    segs = sorted(dc_data.get("segment_counts", {}).keys())
    seg_opts = "".join(f"<option value='{tpl.esc(s)}'>{tpl.esc(s)} ({dc_data['segment_counts'][s]})</option>" for s in segs)
    seg_cards = "".join(
        f"<div class='kpi'><div class='lbl'>{tpl.esc(seg)} ({dc_data['segment_counts'].get(seg, 0)})</div>"
        f"<div style='font-size:12px;margin-top:4px;color:var(--muted)'>{tpl.esc(desc)}</div></div>"
        for seg, desc in dc_data.get("segment_descriptions", {}).items()
    )
    rows = []
    evidence_cards = []
    for r in issuers:
        has_10k = bool(r.get("uncommenced_leases_usd_b") is not None or r.get("disclosed_power_capacity_mw") is not None)
        capex_disp = (
            f"{tpl.fmt_num(r['observed_capex_usd_b'], '$', 'B', 1)} ({r['capex_to_rev_pct']:.1f}%)"
            if r.get("observed_capex_usd_b") is not None and r.get("capex_to_rev_pct") is not None
            else f"<span class='muted'>{tpl.fmt_num(r['capex_intensity_proxy_pct'], suffix='%', digits=1)}*</span>"
        )
        on_bs_disp = tpl.fmt_num(r.get("on_bs_leases_usd_b"), "$", "B", 1) if r.get("on_bs_leases_usd_b") is not None else "—"
        uncomm_disp = (
            f"<strong style='color:var(--warn)'>{tpl.fmt_num(r['uncommenced_leases_usd_b'], '$', 'B', 1)}</strong>"
            if r.get("uncommenced_leases_usd_b") is not None
            else "<span class='muted'>—</span>"
        )
        mw_disp = (
            f"<strong style='color:var(--accent)'>{r['disclosed_power_capacity_mw']:,.0f} MW</strong>"
            if r.get("disclosed_power_capacity_mw") is not None
            else "<span class='muted'>—</span>"
        )
        rows.append(
            f"<tr data-seg='{tpl.esc(r['tech_segment'])}' data-dc='{'1' if r['is_data_center_ai'] else '0'}' "
            f"data-risk='{tpl.esc(r['spv_lease_power_risk'])}' data-10k='{'1' if has_10k else '0'}' "
            f"data-q='{tpl.esc((r['ticker'] + ' ' + r['entity_name'] + ' ' + r['tech_segment'] + ' ' + r['sub_industry']).lower())}'>"
            f"<td><a href='/adam/coverage/reports/{tpl.esc(r['ticker'])}_report.html'><strong>{tpl.esc(r['ticker'])}</strong></a>"
            f"<div class='muted' style='font-size:11px'>{tpl.esc(r['entity_name'][:26])}</div></td>"
            f"<td><span class='badge b-purp'>{tpl.esc(r['tech_segment'])}</span><div class='muted' style='font-size:11px'>{tpl.esc(r['sub_industry'][:26])}</div></td>"
            f"<td class='num'>{tpl.fmt_num(r['market_cap_usd_b'], '$', 'B', 1)}</td>"
            f"<td class='num'>{capex_disp}</td>"
            f"<td class='num'>{on_bs_disp}</td>"
            f"<td class='num'>{uncomm_disp}</td>"
            f"<td class='num'>{tpl.fmt_num(r.get('lease_adjusted_net_leverage_x') if r.get('lease_adjusted_net_leverage_x') is not None else r['net_leverage_x'], suffix='x')}</td>"
            f"<td class='num'>{mw_disp}</td>"
            f"<td><span class='badge b-obs'>{tpl.esc(r['shadow_rating'])}</span> <span class='muted mono'>({tpl.esc(r.get('agency_sp'))})</span></td>"
            f"<td><span class='{tpl.badge_cls('FAIL' if r['spv_lease_power_risk']=='HIGH' else ('HOLD' if r['spv_lease_power_risk']=='MODERATE' else 'PASS'))}'>{tpl.esc(r['spv_lease_power_risk'])}</span></td>"
            f"<td class='num'>{tpl.fmt_num(r['upside_pct'], suffix='%', digits=1)}</td></tr>"
        )
        if has_10k:
            sec_link = (
                f"<a href='{tpl.esc(r['filing_10k_uri'])}' target='_blank' rel='noopener'>SEC 10-K ({tpl.esc(r.get('filing_10k_date') or 'latest')}) ↗</a>"
                if r.get("filing_10k_uri")
                else "SEC 10-K"
            )
            parts = []
            if r.get("uncommenced_leases_usd_b") is not None:
                parts.append(
                    f"<div><span class='badge b-hold'>OBSERVED_10K_EXCERPT</span> "
                    f"<strong>Uncommenced AI/DC Leases: ${r['uncommenced_leases_usd_b']:,.2f}B</strong> "
                    f"(+ On-BS ASC 842: ${r.get('on_bs_leases_usd_b') or 0:,.1f}B)</div>"
                    f"<p class='sub' style='margin:4px 0 6px;font-family:monospace;font-size:11.5px'>“{tpl.esc(r.get('uncommenced_excerpt') or '')}”</p>"
                )
            if r.get("disclosed_power_capacity_mw") is not None:
                parts.append(
                    f"<div><span class='badge b-obs'>OBSERVED_10K_EXCERPT</span> "
                    f"<strong>Disclosed Power / Critical-Load Capacity: {r['disclosed_power_capacity_mw']:,.0f} MW</strong></div>"
                    f"<p class='sub' style='margin:4px 0 0;font-family:monospace;font-size:11.5px'>“{tpl.esc(r.get('power_capacity_excerpt') or '')}”</p>"
                )
            evidence_cards.append(
                f"<div class='kpi' style='text-align:left'>"
                f"<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px'>"
                f"<a href='/adam/coverage/reports/{tpl.esc(r['ticker'])}_report.html'><strong>{tpl.esc(r['ticker'])} — {tpl.esc(r['entity_name'])}</strong></a>"
                f"<span class='mono' style='font-size:11px'>{sec_link}</span></div>"
                f"{''.join(parts)}</div>"
            )

    tot_on_bs = dc_data.get("total_on_bs_leases_usd_b", 0.0)
    tot_uncomm = dc_data.get("total_uncommenced_leases_usd_b", 0.0)
    tot_gw = dc_data.get("total_disclosed_power_gw", 0.0)
    tot_capex = dc_data.get("total_observed_capex_usd_b", 0.0)
    obs_xbrl_n = dc_data.get("xbrl_leases_observed_count", 0)
    obs_uncomm_n = dc_data.get("uncommenced_leases_observed_count", 0)
    obs_mw_n = dc_data.get("power_capacity_observed_count", 0)

    return _head("ADAM OS v30.3 — Tech Sector & Data Center / AI Infrastructure Monitor") + f"""
  <div class="brand">ADAM OS v30.3 // TECH SECTOR FILTER &amp; DATA CENTER / AI INFRASTRUCTURE MONITOR</div>
  <h1>Data Center, AI Compute, Hyperscaler Leases &amp; MW Power Monitor</h1>
  <p class="sub">Tracking {dc_data['monitored_count']} Tech &amp; AI Infrastructure issuers ({dc_data['data_center_core_count']} core Data Center / Power / Silicon names · ${dc_data['total_mkt_cap_usd_b']:,.0f}B combined market cap) with live SEC EDGAR ASC 842 lease liabilities, off-balance-sheet uncommenced DC commitments, observed CapEx, and verbatim 10-K MW capacity · Updated {tpl.esc(dc_data['as_of'][:10])}</p>
  <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px">
    <a class="btn" href="/adam/coverage/index.html">Full Coverage Hub (122)</a>
    <a class="btn" href="/adam/sectors/">11-GICS Sectors</a>
    <a class="btn" href="/adam/portfolio/">Portfolio Analytics</a>
    <a class="btn" href="/adam/api/datacenter_monitor.json">Data Center API JSON</a>
    <button class="btn" type="button" onclick="window.AdamHandoff&&window.AdamHandoff.open()">Handoff AI Infra Brief ↗</button>
  </div>
  <div class="grid" style="margin-bottom:14px">
    <div class="kpi"><div class="lbl">On-BS ASC 842 Leases [OBSERVED_XBRL]</div><div class="val">${tot_on_bs:,.1f}B</div><div class="sub">{obs_xbrl_n} / {dc_data['monitored_count']} issuers observed via SEC CompanyFacts</div></div>
    <div class="kpi"><div class="lbl">Uncommenced AI/DC Leases [OBSERVED_10K]</div><div class="val" style="color:var(--warn)">${tot_uncomm:,.1f}B</div><div class="sub">{obs_uncomm_n} hyperscalers with verbatim off-BS commitments</div></div>
    <div class="kpi"><div class="lbl">Disclosed Power Capacity [OBSERVED_10K]</div><div class="val" style="color:var(--accent)">{tot_gw:,.2f} GW</div><div class="sub">{obs_mw_n} Power/Grid &amp; DC REIT filings extracted verbatim</div></div>
    <div class="kpi"><div class="lbl">Observed Annual CapEx [OBSERVED_XBRL]</div><div class="val">${tot_capex:,.1f}B</div><div class="sub">Direct US-GAAP cash flow CapEx (non-proxy)</div></div>
  </div>
  <div class="grid">{seg_cards}</div>
  <div class="card">
    <h2>Interactive Tech, Hyperscaler Lease &amp; MW Power Screener</h2>
    <p class="sub" style="margin-top:-4px">Lease-Adj Lev = <code>(Total Debt + On-BS ASC 842 Leases − Cash) / EBITDA</code>. Zero fabricated numbers: blank cells denote <code>UNDISCLOSED</code> in latest SEC filing (* indicates EBITDA−FCF CapEx proxy).</p>
    <div class="controls">
      <input id="dc-q" type="search" placeholder="Filter ticker, segment, sub-industry (MSFT, META, EQIX, DLR, VST...)" style="min-width:260px">
      <select id="dc-seg" aria-label="Filter tech segment"><option value="">All Tech / AI Segments ({len(segs)})</option>{seg_opts}</select>
      <select id="dc-core" aria-label="Filter core data center"><option value="">All Tech &amp; AI Infra</option><option value="1">Core Data Center &amp; AI Power Only ({dc_data['data_center_core_count']})</option></select>
      <select id="dc-10k" aria-label="Filter 10-K disclosures"><option value="">All Filings</option><option value="1">10-K MW or Uncommenced Lease Disclosed ({len(evidence_cards)})</option></select>
      <select id="dc-risk" aria-label="Filter SPV lease power risk"><option value="">All Power/SPV Risk Levels</option><option value="HIGH">HIGH Lease/Power Risk</option><option value="MODERATE">MODERATE Risk</option></select>
      <span class="mono muted" id="dc-cnt" style="align-self:center">Showing {len(issuers)} / {len(issuers)}</span>
    </div>
    <div style="overflow-x:auto">
      <table id="dc-tbl"><thead><tr>
        <th>Issuer</th><th>Segment &amp; Sub-Industry</th><th class="num">Mkt Cap</th>
        <th class="num">Obs CapEx (% Rev)</th><th class="num">On-BS Leases</th><th class="num">Uncommenced DC</th>
        <th class="num">Lease-Adj Lev</th><th class="num">MW Power</th>
        <th>ADAM (S&amp;P)</th><th>Lease/Power Risk</th><th class="num">Upside</th>
      </tr></thead><tbody>{''.join(rows)}</tbody></table>
    </div>
  </div>
  <div class="card">
    <h2>Verbatim SEC 10-K Evidence Ledger — Off-Balance-Sheet DC Leases &amp; MW Power Capacity</h2>
    <p class="sub">Every dollar of uncommenced lease commitment and megawatt of power capacity above is extracted verbatim out of official <code>sec.gov</code> 10-K filings by <code>scripts/pipeline/ingest_dc_filings.py</code>.</p>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:12px">{''.join(evidence_cards)}</div>
  </div>
</main>
<script>(()=>{{
  const q=document.getElementById('dc-q'), seg=document.getElementById('dc-seg'), core=document.getElementById('dc-core'), d10k=document.getElementById('dc-10k'), risk=document.getElementById('dc-risk'), cnt=document.getElementById('dc-cnt');
  const rows=[...document.querySelectorAll('#dc-tbl tbody tr')];
  function f(){{
    const t=q.value.toLowerCase(), sv=seg.value, cv=core.value, kv=d10k.value, rv=risk.value; let n=0;
    rows.forEach(r=>{{
      const ok=(!t||r.dataset.q.includes(t))&&(!sv||r.dataset.seg===sv)&&(!cv||r.dataset.dc===cv)&&(!kv||r.dataset['10k']===kv)&&(!rv||r.dataset.risk===rv);
      r.style.display=ok?'':'none'; if(ok) n++;
    }});
    cnt.textContent=`Showing ${{n}} / ${{rows.length}}`;
  }}
  [q,seg,core,d10k,risk].forEach(el=>el.addEventListener(el===q?'input':'change',f));
}})();</script></body></html>"""


def _render_portfolio_page(port: dict[str, Any]) -> str:
    bands = port["rating_band_distribution"]
    max_b = max(bands.values(), default=1) or 1
    band_bars = "".join(
        f"<rect x='{28+i*105}' y='{110-(cnt/max_b)*82:.1f}' width='72' height='{max(4,(cnt/max_b)*82):.1f}' rx='4' fill='{col}' opacity='0.85'/>"
        f"<text x='{64+i*105}' y='{103-(cnt/max_b)*82:.1f}' fill='var(--text)' font-size='11' font-family='monospace' text-anchor='middle'>{cnt}</text>"
        f"<text x='{64+i*105}' y='128' fill='var(--muted)' font-size='10.5' font-family='monospace' text-anchor='middle'>{lbl}</text>"
        for i, ((lbl, cnt), col) in enumerate(zip(bands.items(), ["#38bdf8", "#10b981", "#34d399", "#f59e0b", "#fb923c", "#ef4444"]))
    )
    band_svg = f"<svg viewBox='0 0 660 140' width='100%' style='max-width:680px' role='img' aria-label='Rating Band Concentration'><rect width='660' height='140' rx='8' fill='var(--panel2)' stroke='var(--border)'/>{band_bars}</svg>"

    stress_rows = "".join(
        f"<tr><td class='mono'>{tpl.esc(s['scenario_id'])}</td><td>{tpl.esc(s['label'])}</td>"
        f"<td class='num'>{s['fallen_angel_count']}</td><td class='mono'>{tpl.esc(', '.join(s['fallen_angels'][:8]) or 'None')}</td>"
        f"<td class='num'>{s['covenant_breach_count']}</td><td class='num'>{s['avg_equity_return_pct']:+.1f}%</td></tr>"
        for s in port["stress_summary"]
    )
    tail_rows = "".join(
        f"<tr><td><a href='/adam/coverage/reports/{tpl.esc(x['ticker'])}_report.html'><strong>{tpl.esc(x['ticker'])}</strong></a></td>"
        f"<td>{tpl.esc(x['sector'])}</td><td><span class='badge b-fail'>{tpl.esc(x['rating'])}</span></td>"
        f"<td class='num'>{tpl.fmt_num(x['merton_dd'], suffix='σ')}</td><td class='num'>{tpl.fmt_num(x['net_lev'], suffix='x')}</td></tr>"
        for x in port["tail_risk_cluster"]
    )
    sec_rows = "".join(
        f"<tr><td>{tpl.esc(x['sector'])}</td><td class='num'>{x['count']}</td><td class='num'>{x['weight_pct']:.1f}%</td><td class='num'>${x['mkt_cap_b']:,.1f}B</td></tr>"
        for x in port["sector_concentration"]
    )
    str_li = "".join(f"<li>{tpl.esc(x)}</li>" for x in port["portfolio_strengths"])
    wk_li = "".join(f"<li>{tpl.esc(x)}</li>" for x in port["portfolio_weaknesses"])

    return _head("ADAM OS v30.3 — Portfolio Strengths, Weaknesses & Tail-Risk Analytics") + f"""
  <div class="brand">ADAM OS v30.3 // PORTFOLIO ANALYTICS, CONCENTRATION &amp; SHOCK ATTRIBUTION</div>
  <h1>Portfolio Strengths, Weaknesses, Concentration &amp; Tail-Risk Dashboard</h1>
  <p class="sub">Universe-wide institutional roll-up across {port['issuer_count']} issuers, {port['gics_sector_count']} GICS sectors, 6 rating bands ({port['ig_share_pct']}% IG / {port['hy_share_pct']}% HY), and 5 macro/supply-chain shock scenarios · Updated {tpl.esc(port['as_of'][:10])}</p>
  <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px">
    <a class="btn" href="/adam/coverage/index.html">Coverage Hub (122)</a>
    <a class="btn" href="/adam/sectors/">11-GICS Sectors</a>
    <a class="btn" href="/adam/datacenter/">Data Center Monitor</a>
    <a class="btn" href="/adam/fortress-hunt/">Fortress &amp; Hunt (Quarterly)</a>
    <a class="btn" href="/adam/api/portfolio_analytics.json">Portfolio API JSON</a>
    <button class="btn" type="button" onclick="window.AdamHandoff&&window.AdamHandoff.open()">Handoff Portfolio Review ↗</button>
  </div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px">
    <div class="card"><h2>Portfolio Strengths</h2><ul>{str_li}</ul></div>
    <div class="card"><h2>Portfolio Weaknesses &amp; Tail Vulnerabilities</h2><ul>{wk_li}</ul></div>
  </div>
  <div class="card"><h2>6-Band Credit Rating Concentration (AAA/AA → CCC)</h2>{band_svg}</div>
  <div class="card" style="overflow-x:auto">
    <h2>5-Scenario Macro &amp; Exogenous Supply-Chain Stress Impact</h2>
    <table><thead><tr><th>Scenario</th><th>Shock Specification</th><th class="num">Fallen Angels</th><th>Fallen Angel Tickers</th><th class="num">Cov. Breaches</th><th class="num">Avg Eq Return</th></tr></thead><tbody>{stress_rows}</tbody></table>
  </div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:14px">
    <div class="card"><h2>11-GICS Sector Concentration</h2><table><thead><tr><th>GICS Sector</th><th class="num">Issuers</th><th class="num">Weight</th><th class="num">Mkt Cap</th></tr></thead><tbody>{sec_rows}</tbody></table></div>
    <div class="card"><h2>Tail-Risk Credit Cluster (Lowest Merton DD)</h2><table><thead><tr><th>Ticker</th><th>Sector</th><th>Rating</th><th class="num">Merton DD</th><th class="num">Net Lev</th></tr></thead><tbody>{tail_rows}</tbody></table></div>
  </div>
</main></body></html>"""


def main() -> int:
    sec_data = json.loads((MODELS_DIR / "sector_analytics.json").read_text(encoding="utf-8"))
    dc_data = json.loads((MODELS_DIR / "datacenter_monitor.json").read_text(encoding="utf-8"))
    port_data = json.loads((MODELS_DIR / "portfolio_analytics.json").read_text(encoding="utf-8"))

    for sub, html_out in (
        ("sectors", _render_sectors_page(sec_data)),
        ("datacenter", _render_datacenter_page(dc_data)),
        ("portfolio", _render_portfolio_page(port_data)),
    ):
        (PUBLIC_DIR / sub).mkdir(parents=True, exist_ok=True)
        (PUBLIC_DIR / sub / "index.html").write_text(html_out, encoding="utf-8")

    print(
        f"Stage 3C Analytics Views Complete: {sec_data['sector_count']} GICS Sectors, "
        f"{dc_data['monitored_count']} Data Center/AI issuers, Portfolio Roll-Up ({port_data['issuer_count']} issuers)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
