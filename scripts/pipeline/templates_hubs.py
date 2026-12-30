"""Stage 3 Hub, Macro & Credit Stress Outlook, Dislocation Scanner, and Pipeline Inspector HTML/MD renderers.

Split from templates_html.py to keep every Python module concise and under 350 lines.
"""
from __future__ import annotations

from typing import Any

import templates_html as tpl


def render_macro_outlook(
    summary: dict[str, Any],
    macro: dict[str, Any],
    stress_matrix: dict[str, Any],
    dislocations: dict[str, Any],
) -> tuple[str, str]:
    ms = macro.get("series", {})
    curve_pts = [(k, ms.get(k, {}).get("value", 0.0)) for k in ("SOFR", "DGS2", "DGS10", "DGS30")]
    max_y = max((v for _, v in curve_pts), default=6.0) or 6.0
    poly = " ".join(f"{60 + i * 145},{125 - (v / max_y) * 95:.1f}" for i, (_, v) in enumerate(curve_pts))
    dots = "".join(
        f'<circle cx="{60 + i * 145}" cy="{125 - (v / max_y) * 95:.1f}" r="5" fill="var(--accent,#38bdf8)"/>'
        f'<text x="{60 + i * 145}" y="{113 - (v / max_y) * 95:.1f}" fill="var(--text,#e6edf7)" font-size="11" font-family="monospace" text-anchor="middle">{v:.2f}%</text>'
        f'<text x="{60 + i * 145}" y="142" fill="var(--muted,#8b9bb4)" font-size="11" font-family="monospace" text-anchor="middle">{k}</text>'
        for i, (k, v) in enumerate(curve_pts)
    )
    curve_svg = (
        '<svg viewBox="0 0 560 154" width="100%" style="max-width:580px;display:block;margin:8px 0">'
        '<rect width="560" height="154" rx="8" fill="var(--panel2,#0a0f18)" stroke="var(--border,#223049)"/>'
        f'<polyline fill="none" stroke="var(--accent,#38bdf8)" stroke-width="2.5" points="{poly}"/>{dots}</svg>'
    )

    # Credit spread curve IG -> BB -> B -> CCC (bps)
    spread_pts = [
        ("IG OAS", (ms.get("BAMLC0A0CM", {}).get("value") or 0) * 100),
        ("BB OAS", (ms.get("BAMLH0A1HYBB", {}).get("value") or 0) * 100),
        ("HY OAS", (ms.get("BAMLH0A0HYM2", {}).get("value") or 0) * 100),
        ("B OAS", (ms.get("BAMLH0A2HYB", {}).get("value") or 0) * 100),
        ("CCC OAS", (ms.get("BAMLH0A3HYC", {}).get("value") or 0) * 100),
    ]
    max_sp = max((v for _, v in spread_pts), default=900.0) or 900.0
    sp_bars = "".join(
        f'<rect x="{32+i*102}" y="{115-(v/max_sp)*90:.1f}" width="72" height="{max(4,(v/max_sp)*90):.1f}" rx="4" fill="{col}" opacity="0.85"/>'
        f'<text x="{68+i*102}" y="{108-(v/max_sp)*90:.1f}" fill="var(--text,#e6edf7)" font-size="10.5" font-family="monospace" text-anchor="middle">{v:.0f}bp</text>'
        f'<text x="{68+i*102}" y="132" fill="var(--muted,#8b9bb4)" font-size="10.5" font-family="monospace" text-anchor="middle">{lbl}</text>'
        for i, ((lbl, v), col) in enumerate(zip(spread_pts, ["#38bdf8", "#10b981", "#f59e0b", "#fb923c", "#ef4444"]))
    )
    spread_svg = (
        '<svg viewBox="0 0 540 144" width="100%" style="max-width:560px;display:block;margin:8px 0">'
        '<rect width="540" height="144" rx="8" fill="var(--panel2,#0a0f18)" stroke="var(--border,#223049)"/>' + sp_bars + "</svg>"
    )

    macro_rows = "".join(
        f"<tr><td class='mono'>{tpl.esc(k)}</td><td>{tpl.esc(v.get('name', k))}</td>"
        f"<td class='num'>{tpl.fmt_num(v.get('value'))}</td><td class='num'>{tpl.fmt_num(v.get('change_1y'))}</td>"
        f"<td class='mono'>{tpl.esc(v.get('observation_date', ''))}</td></tr>"
        for k, v in ms.items()
    )
    stress_rows = "".join(
        f"<tr><td class='mono'>{tpl.esc(sc['scenario_id'])}</td><td>{tpl.esc(sc['label'])}</td>"
        f"<td class='num'>{sc['fallen_angel_count']}</td><td class='mono'>{tpl.esc(', '.join(sc['fallen_angels'][:10]) or 'None')}</td>"
        f"<td class='num'>{sc['covenant_breach_count']}</td><td class='num'>{tpl.fmt_num(sc['avg_equity_return_pct'], suffix='%', digits=1)}</td></tr>"
        for sc in stress_matrix.get("scenarios", [])
    )
    disl_list = dislocations.get("dislocations", [])[:18]
    disl_rows = "".join(
        f"<tr><td><a href='../reports/{tpl.esc(d['ticker'])}_report.html'><strong>{tpl.esc(d['ticker'])}</strong></a> · {tpl.esc(d['entity_name'][:28])}</td>"
        f"<td><span class='{tpl.badge_cls(d['dislocation_type'])}'>{tpl.esc(d['dislocation_type'])}</span></td>"
        f"<td><span class='badge b-obs'>{tpl.esc(d['shadow_rating'])}</span> / {tpl.esc(d.get('agency_sp'))}</td>"
        f"<td class='num'>{tpl.fmt_num(d.get('merton_dd'), suffix='σ')}</td>"
        f"<td class='num'>{tpl.fmt_num(d.get('adam_target'), '$')} vs {tpl.fmt_num(d.get('street_target'), '$')}</td>"
        f"<td class='num'>{tpl.fmt_num(d.get('upside_pct'), suffix='%', digits=1)}</td></tr>"
        for d in disl_list
    )
    sec_rows = "".join(
        f"<tr><td><a href='/adam/sectors/'>{tpl.esc(s['sector'])}</a></td><td class='num'>{s['count']}</td>"
        f"<td class='num'>{tpl.fmt_num(s['total_mkt_cap_usd_b'], '$', 'B', 1)}</td>"
        f"<td class='num'>{tpl.fmt_num(s['avg_net_leverage_x'], suffix='x')}</td>"
        f"<td class='num'>{tpl.fmt_num(s['avg_upside_pct'], suffix='%', digits=1)}</td></tr>"
        for s in summary["sector_summary"]
    )
    books = summary.get("model_books", {})
    book_cards = "".join(
        f"<div class='kpi'><div class='lbl'>{tpl.esc(lbl)}</div><div class='val' style='font-size:13px;line-height:1.6'>"
        + ", ".join(f"<a href='../reports/{tpl.esc(t)}_report.html'>{tpl.esc(t)}</a>" for t in books.get(key, []))
        + "</div></div>"
        for key, lbl in [
            ("fortress_ig_core", "Book 1: Fortress IG Core"),
            ("crossover_rising_stars", "Book 2: Crossover & Rising Stars"),
            ("hy_distressed_watch", "Book 3: HY / Distressed Surveillance"),
        ]
    )
    bd = summary.get("bucket_distribution", {})
    icnt = summary["issuer_count"]
    html_doc = f"""<!DOCTYPE html><html lang="en" data-theme="obsidian"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADAM Macro, Credit Spread &amp; {icnt}-Issuer Stress Outlook</title>
<link rel="stylesheet" href="/adam/shared/ui/adam_tokens.css">
<link rel="stylesheet" href="/adam/shared/ui/adam_print.css" media="print">
<script src="/adam/shared/ui/adam_shell.js" defer></script>
<script src="/adam/shared/ui/adam_handoff.js" defer></script>
<style>{tpl.BASE_CSS}</style></head><body><div id="adam-shell-mount"></div><div class="wrap">
  <div class="topbar">
    <span class="brand">ADAM OS v30.3 // MACRO, 5-SCENARIO CREDIT STRESS &amp; DISLOCATION OUTLOOK</span>
    <nav class="nav">
      <a href="../index.html">Coverage Hub ({icnt})</a>
      <a href="/adam/sectors/">11-GICS Sectors</a>
      <a href="/adam/datacenter/">Data Centers</a>
      <a href="/adam/portfolio/">Portfolio</a>
      <a href="../process.html">Pipeline Process</a>
      <a href="../models/coverage_universe_models.csv">CSV Export</a>
      <a href="../../api/stress_matrix.json">Stress JSON</a>
    </nav>
  </div>
  <h1>Macro Rates, IG→CCC Credit Spreads &amp; {icnt}-Issuer Stress Outlook</h1>
  <p class="sub">Generated {tpl.esc(summary['as_of'][:10])} · Live FRED (11 series) + SEC EDGAR XBRL + Street Consensus · Buckets: IG={bd.get('IG',0)} · BB={bd.get('BB',0)} · B={bd.get('B',0)} · CCC={bd.get('CCC',0)}</p>
  <div class="grid">{book_cards}</div>
  <div class="card"><h2>5-Scenario Macro &amp; Supply-Chain Stress Matrix ({icnt} Issuers)</h2>
    <table><thead><tr><th>Scenario</th><th>Macro Shock</th><th class="num">Fallen Angels</th><th>Fallen Angel Tickers</th><th class="num">Cov. Breaches</th><th class="num">Avg Eq Return</th></tr></thead><tbody>{stress_rows}</tbody></table>
  </div>
  <div class="card"><h2>Credit-vs-Equity Dislocation Scanner (Top 18 Signals)</h2>
    <table><thead><tr><th>Issuer</th><th>Dislocation Signal</th><th>ADAM / S&amp;P</th><th class="num">Merton DD</th><th class="num">ADAM vs Street TP</th><th class="num">Upside</th></tr></thead><tbody>{disl_rows}</tbody></table>
  </div>
  <div class="card"><h2>Live US Treasury Curve &amp; IG→CCC Credit Spreads (FRED Observed)</h2>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px">{curve_svg}{spread_svg}</div>
    <table><thead><tr><th>Series</th><th>Indicator</th><th class="num">Latest</th><th class="num">1Y Δ</th><th>Obs Date</th></tr></thead><tbody>{macro_rows}</tbody></table>
  </div>
  <div class="card"><h2>11-GICS Coverage Universe Sector Rollup ({icnt} Issuers)</h2>
    <table><thead><tr><th>Sector</th><th class="num">Issuers</th><th class="num">Total Mkt Cap</th><th class="num">Avg Net Lev</th><th class="num">Avg Upside</th></tr></thead><tbody>{sec_rows}</tbody></table>
  </div>
</div></body></html>"""

    md_doc = "\n".join([
        f"# ADAM Macro, Credit Spread & {icnt}-Issuer Stress Outlook",
        f"> Generated `{summary['as_of']}` from live FRED (11 series), SEC EDGAR XBRL, Wall Street Consensus, and 8-K/News feeds.",
        f"> Credit Buckets: IG=`{bd.get('IG',0)}` | BB=`{bd.get('BB',0)}` | B=`{bd.get('B',0)}` | CCC=`{bd.get('CCC',0)}`",
        "",
        "## 5-Scenario Macro & Supply-Chain Credit Stress Summary",
        *[
            f"- **{sc['scenario_id']}** ({sc['label']}): Fallen Angels=`{sc['fallen_angel_count']}` (`{', '.join(sc['fallen_angels'][:10]) or 'None'}`), "
            f"Covenant Breaches=`{sc['covenant_breach_count']}`, Avg Equity Return=`{sc['avg_equity_return_pct']}%`"
            for sc in stress_matrix.get("scenarios", [])
        ],
        "",
        "## Live FRED Macro & IG→CCC Credit Spreads",
        *[f"- **{k}** ({v.get('name', k)}): `{v.get('value')}` as of `{v.get('observation_date')}` (1Y Δ `{v.get('change_1y')}`)" for k, v in ms.items()],
        "",
        "## Model Books",
        f"- **Fortress IG Core:** {', '.join(books.get('fortress_ig_core', []))}",
        f"- **Crossover & Rising Stars:** {', '.join(books.get('crossover_rising_stars', []))}",
        f"- **HY / Distressed Watch:** {', '.join(books.get('hy_distressed_watch', []))}",
        "",
    ])
    return html_doc, md_doc


def _rating_band(rtg: str) -> str:
    r = str(rtg or "BBB").upper()
    if r.startswith("AAA") or r.startswith("AA"):
        return "AAA/AA"
    if r.startswith("A"):
        return "A"
    if r.startswith("BBB"):
        return "BBB"
    if r.startswith("BB"):
        return "BB"
    if r.startswith("B"):
        return "B"
    return "CCC"


def render_coverage_hub(
    summary: dict[str, Any],
    stress_matrix: dict[str, Any],
    dislocations: dict[str, Any],
) -> str:
    ms = summary.get("macro_snapshot", {})
    bd = summary.get("bucket_distribution", {})
    rb_dist = summary.get("rating_band_distribution", {})
    rec_sc = next((s for s in stress_matrix.get("scenarios", []) if s["scenario_id"] == "RECESSION_SHOCK"), {})
    icnt = summary["issuer_count"]
    rows = []
    tech_segments: set[str] = set()
    for r in summary["issuers"]:
        disl = r.get("dislocation_type", "ALIGNED")
        hitl = "1" if r.get("hitl_divergence_flag") else "0"
        tseg = r.get("tech_segment") or ""
        if tseg:
            tech_segments.add(tseg)
        band = _rating_band(r.get("shadow_rating", "BBB"))
        dc_flag = "1" if r.get("is_data_center_ai") else "0"
        hitl_badge = ' <span class="badge b-hold" title="HITL Model/Agency/Street Divergence">HITL</span>' if hitl == "1" else ""
        dc_badge = ' <span class="badge b-purp" title="Data Center / AI Infrastructure">DC/AI</span>' if dc_flag == "1" else ""
        rows.append(
            f"<tr data-sector='{tpl.esc(r['sector'])}' data-bucket='{tpl.esc(r['credit_bucket'])}' "
            f"data-band='{tpl.esc(band)}' data-tseg='{tpl.esc(tseg)}' data-dc='{dc_flag}' "
            f"data-disl='{tpl.esc(disl)}' data-hitl='{hitl}' "
            f"data-q='{tpl.esc(r['ticker'] + ' ' + r['entity_name'] + ' ' + r['sector'] + ' ' + str(r.get('sub_industry') or '') + ' ' + tseg + ' ' + r['shadow_rating'] + ' ' + str(r.get('agency_sp')))}'>"
            f"<td><strong>{tpl.esc(r['ticker'])}</strong>{dc_badge}{hitl_badge}"
            f"<div class='muted' style='font-size:11px'>{tpl.esc(r['entity_name'][:30])}</div></td>"
            f"<td>{tpl.esc(r['sector'])}<div class='muted' style='font-size:11px'>{tpl.esc(str(r.get('sub_industry') or '')[:26])}</div></td>"
            f"<td class='num'>{tpl.fmt_num(r['price'], '$')}</td>"
            f"<td class='num'>{tpl.fmt_num(r['target_price'], '$')}</td>"
            f"<td class='num'>{tpl.fmt_num(r.get('street_target_mean'), '$')}</td>"
            f"<td class='num'>{tpl.fmt_num(r['upside_pct'], suffix='%', digits=1)}</td>"
            f"<td><span class='{tpl.badge_cls(r['recommendation'])}'>{tpl.esc(r['recommendation'])}</span></td>"
            f"<td><span class='{tpl.badge_cls(r['credit_bucket'])}'>{tpl.esc(r['shadow_rating'])}</span> <span class='muted mono' style='font-size:11px'>({tpl.esc(r.get('agency_sp'))})</span></td>"
            f"<td class='num'>{tpl.fmt_num(r.get('merton_dd'), suffix='σ')}</td>"
            f"<td class='num'>{tpl.fmt_num(r['net_leverage_x'], suffix='x')}</td>"
            f"<td><span class='{tpl.badge_cls(disl)}'>{tpl.esc(disl.replace('_',' ')[:18])}</span></td>"
            f"<td class='mono'><a href='reports/{tpl.esc(r['ticker'])}_report.html'>Report</a> · "
            f"<a href='presentations/{tpl.esc(r['ticker'])}_ic_deck.html'>Deck</a> · "
            f"<a href='models/{tpl.esc(r['ticker'])}.model.json'>JSON</a></td></tr>"
        )
    sectors = sorted({r["sector"] for r in summary["issuers"]})
    sec_opts = "".join(f"<option value='{tpl.esc(s)}'>{tpl.esc(s)}</option>" for s in sectors)
    tseg_opts = "".join(f"<option value='{tpl.esc(s)}'>{tpl.esc(s)}</option>" for s in sorted(tech_segments))
    return f"""<!DOCTYPE html><html lang="en" data-theme="obsidian"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADAM Institutional Coverage Universe — {icnt} Issuers across {len(sectors)} GICS Sectors</title>
<link rel="stylesheet" href="/adam/shared/ui/adam_tokens.css">
<link rel="stylesheet" href="/adam/shared/ui/adam_print.css" media="print">
<script src="/adam/shared/ui/adam_shell.js" defer></script>
<script src="/adam/shared/ui/adam_handoff.js" defer></script>
<style>{tpl.BASE_CSS}</style></head><body><div id="adam-shell-mount"></div><div class="wrap">
  <div class="topbar">
    <span class="brand">ADAM OS v30.3 // {icnt}-ISSUER 11-GICS COVERAGE, CYCLICAL/SECULAR RATINGS &amp; DISLOCATIONS</span>
    <nav class="nav">
      <a href="/adam/sectors/">11-GICS Sectors</a>
      <a href="/adam/datacenter/">Data Center Monitor ({summary.get('datacenter_monitored_count', 0)})</a>
      <a href="/adam/portfolio/">Portfolio Analytics</a>
      <a href="outlooks/macro_credit_outlook.html">5-Scenario Stress Outlook</a>
      <a href="process.html">Show the Process</a>
      <a href="models/coverage_universe_models.csv">CSV</a>
      <a href="/adam/guide/#rating-methodology">Rating Methodology</a>
    </nav>
  </div>
  <h1>Institutional Coverage Universe ({icnt} Issuers · 11 GICS Sectors · AAA to CCC)</h1>
  <p class="sub">4 Credit Models + Cyclical/Secular/Policy/LMT Rating Bridge + 5 Valuation Methods + Street Consensus + SEC 8-K + 5-Scenario Stress + Live Browser Sliders · Updated {tpl.esc(summary['as_of'][:10])}</p>
  <div class="grid">
    <div class="kpi"><div class="lbl">Coverage (IG/BB/B/CCC)</div><div class="val" style="font-size:16px">{bd.get('IG',0)} / {bd.get('BB',0)} / {bd.get('B',0)} / {bd.get('CCC',0)}</div></div>
    <div class="kpi"><div class="lbl">GICS Sectors / DC-AI</div><div class="val" style="font-size:16px">{len(sectors)} / {summary.get('datacenter_monitored_count',0)}</div></div>
    <div class="kpi"><div class="lbl">US 10Y (DGS10)</div><div class="val">{tpl.fmt_num(ms.get('DGS10', {}).get('value'), suffix='%')}</div></div>
    <div class="kpi"><div class="lbl">IG / HY / CCC OAS</div><div class="val" style="font-size:15px">{tpl.fmt_num((ms.get('BAMLC0A0CM',{}).get('value') or 0)*100,digits=0)} / {tpl.fmt_num((ms.get('BAMLH0A0HYM2',{}).get('value') or 0)*100,digits=0)} / {tpl.fmt_num((ms.get('BAMLH0A3HYC',{}).get('value') or 0)*100,digits=0)}bp</div></div>
    <div class="kpi"><div class="lbl">Recession Fallen Angels</div><div class="val">{rec_sc.get('fallen_angel_count', 0)} issuers</div></div>
    <div class="kpi"><div class="lbl">Dislocations / HITL</div><div class="val" style="font-size:16px">{len(dislocations.get('dislocations', []))} / {summary.get('hitl_divergence_count', 0)}</div></div>
  </div>
  <div class="controls">
    <input id="q" type="search" placeholder="Search ticker, company, sub-industry, rating..." aria-label="Search issuers" style="min-width:220px">
    <select id="sec" aria-label="Filter GICS sector"><option value="">All 11 GICS Sectors ({len(sectors)})</option>{sec_opts}</select>
    <select id="band" aria-label="Filter rating band"><option value="">All 6 Rating Bands</option><option value="AAA/AA">AAA / AA ({rb_dist.get('AAA/AA',0)})</option><option value="A">A ({rb_dist.get('A',0)})</option><option value="BBB">BBB ({rb_dist.get('BBB',0)})</option><option value="BB">BB ({rb_dist.get('BB',0)})</option><option value="B">B ({rb_dist.get('B',0)})</option><option value="CCC">CCC ({rb_dist.get('CCC',0)})</option></select>
    <select id="tseg" aria-label="Filter tech and data center segment"><option value="">All Tech / Data Center</option><option value="DC_ONLY">Core Data Center / AI Infra</option>{tseg_opts}</select>
    <select id="disl" aria-label="Filter dislocation"><option value="">All Dislocations</option><option value="ANY_DISL">Dislocated Only</option><option value="CREDIT_FORTRESS_VS_EQUITY_DISCOUNT">Fortress Discount</option><option value="EQUITY_EUPHORIA_VS_CREDIT_STRESS">Equity Euphoria vs Stress</option><option value="FALLEN_ANGEL_RISK">Fallen Angel Risk</option></select>
    <select id="hitl" aria-label="Filter HITL"><option value="">All Governance</option><option value="1">HITL Divergence Only ({summary.get('hitl_divergence_count',0)})</option></select>
    <span class="mono muted" id="cnt" style="align-self:center">Showing {icnt} / {icnt}</span>
  </div>
  <div class="card" style="overflow-x:auto">
    <table id="tbl"><thead><tr>
      <th>Issuer</th><th>GICS Sector / Sub-Industry</th><th class="num">Price</th><th class="num">ADAM TP</th><th class="num">Street TP</th>
      <th class="num">Upside</th><th>Stance</th><th>ADAM (S&amp;P)</th><th class="num">Merton DD</th><th class="num">Net Lev</th><th>Dislocation</th><th>Deliverables</th>
    </tr></thead><tbody>{''.join(rows)}</tbody></table>
  </div>
</div>
<script>(()=>{{
  const q=document.getElementById('q'),s=document.getElementById('sec'),bd=document.getElementById('band'),ts=document.getElementById('tseg'),d=document.getElementById('disl'),h=document.getElementById('hitl'),cnt=document.getElementById('cnt');
  const rows=[...document.querySelectorAll('#tbl tbody tr')];
  function f(){{
    const t=q.value.toLowerCase(),sec=s.value,bv=bd.value,tv=ts.value,dv=d.value,hv=h.value; let shown=0;
    rows.forEach(r=>{{
      const rd=r.dataset.disl;
      const okDisl=!dv||(dv==='ANY_DISL'?rd!=='ALIGNED':rd===dv);
      const okTech=!tv||(tv==='DC_ONLY'?r.dataset.dc==='1':r.dataset.tseg===tv);
      const ok=(!t||r.dataset.q.toLowerCase().includes(t))&&(!sec||r.dataset.sector===sec)&&(!bv||r.dataset.band===bv)&&okTech&&okDisl&&(!hv||r.dataset.hitl===hv);
      r.style.display=ok?'':'none'; if(ok) shown++;
    }});
    cnt.textContent=`Showing ${{shown}} / ${{rows.length}}`;
  }}
  [q,s,bd,ts,d,h].forEach(el=>el.addEventListener(el===q?'input':'change',f));
}})();</script>
</body></html>"""


def render_process_html(run_record: dict[str, Any]) -> str:
    stages = run_record["stages"]
    stage_cards = "".join(
        f"<div class='card'><h2>{tpl.esc(st['stage'])} — {tpl.esc(st['name'])}</h2>"
        f"<p class='sub'><span class='{tpl.badge_cls(st['status'])}'>{tpl.esc(st['status'])}</span> · Script: <code class='mono'>{tpl.esc(st['script'])}</code></p>"
        f"<p>{tpl.esc(st['summary'])}</p>"
        f"<div class='prov'>Outputs: {tpl.esc(', '.join(st['outputs']))}<br>SHA-256: {tpl.esc(st['output_sha256'])}</div></div>"
        for st in stages
    )
    return f"""<!DOCTYPE html><html lang="en" data-theme="obsidian"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADAM Live Pipeline Process &amp; Provenance Inspector</title>
<link rel="stylesheet" href="/adam/shared/ui/adam_tokens.css">
<link rel="stylesheet" href="/adam/shared/ui/adam_print.css" media="print">
<script src="/adam/shared/ui/adam_shell.js" defer></script>
<script src="/adam/shared/ui/adam_handoff.js" defer></script>
<style>{tpl.BASE_CSS}</style></head><body><div id="adam-shell-mount"></div><div class="wrap">
  <div class="topbar">
    <span class="brand">ADAM OS v30.3 // SHOW THE PROCESS — VERIFIABLE 5-STAGE PIPELINE</span>
    <nav class="nav">
      <a href="index.html">Coverage Hub ({run_record['issuer_count']})</a>
      <a href="/adam/sectors/">11-GICS Sectors</a>
      <a href="/adam/datacenter/">Data Centers</a>
      <a href="/adam/portfolio/">Portfolio</a>
      <a href="outlooks/macro_credit_outlook.html">Macro &amp; Stress Outlook</a>
      <a href="/adam/guide/">Field Guide &amp; FAQ</a>
      <a href="/adam/api/pipeline_runs.json">Run Ledger JSON</a>
    </nav>
  </div>
  <h1>End-to-End Institutional Data → Intel → Model → Deliverable Lineage</h1>
  <p class="sub">Run ID: <code class="mono">{tpl.esc(run_record['run_id'])}</code> · Executed {tpl.esc(run_record['as_of'])} · Zero LLM Hallucinated Math (PDIL Deterministic Core)</p>
  {stage_cards}
</div></body></html>"""
