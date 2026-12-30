"""Self-contained institutional HTML + inline SVG templates for Stage 3 reports, IC decks, outlooks, and hubs.

Zero external CDN dependencies, XSS-escaped, print-to-PDF ready, and dark/obsidian institutional styling.
"""
from __future__ import annotations

import html
from typing import Any

BASE_CSS = """
:root{--bg:#070a0f;--panel:#0e1420;--panel2:#131b2b;--border:#223049;--text:#e6edf7;--muted:#8b9bb4;
--accent:#38bdf8;--green:#10b981;--amber:#f59e0b;--red:#ef4444;--mono:'JetBrains Mono',ui-monospace,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1180px;margin:0 auto;padding:24px 20px 64px}
.topbar{display:flex;flex-wrap:wrap;gap:12px;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border);padding-bottom:14px;margin-bottom:22px}
.brand{font-family:var(--mono);font-size:12px;letter-spacing:.08em;color:var(--accent);text-transform:uppercase}
.nav{display:flex;flex-wrap:wrap;gap:14px;font-size:13px}
h1{margin:0 0 6px;font-size:26px;letter-spacing:-.02em}h2{margin:26px 0 10px;font-size:16px;color:#cbd5e1;border-bottom:1px solid var(--border);padding-bottom:6px;text-transform:uppercase;letter-spacing:.05em;font-family:var(--mono)}
.sub{color:var(--muted);font-size:13px;margin:0 0 16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}
.kpi{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:12px 14px}
.kpi .lbl{font-size:11px;color:var(--muted);text-transform:uppercase;font-family:var(--mono);letter-spacing:.04em}
.kpi .val{font-size:20px;font-weight:700;margin-top:4px;font-family:var(--mono)}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:18px;margin:14px 0}
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-family:var(--mono);font-size:11px;font-weight:600}
.b-pass,.b-out{background:rgba(16,185,129,.15);color:#34d399;border:1px solid rgba(16,185,129,.35)}
.b-hold,.b-mkt{background:rgba(245,158,11,.15);color:#fbbf24;border:1px solid rgba(245,158,11,.35)}
.b-fail,.b-und{background:rgba(239,68,68,.15);color:#f87171;border:1px solid rgba(239,68,68,.35)}
.b-obs{background:rgba(56,189,248,.14);color:#7dd3fc;border:1px solid rgba(56,189,248,.3)}
table{width:100%;border-collapse:collapse;font-size:13px;margin:8px 0}
th,td{padding:8px 10px;border-bottom:1px solid var(--border);text-align:left}
th{font-family:var(--mono);font-size:11px;text-transform:uppercase;color:var(--muted);background:var(--panel2)}
td.num,th.num{text-align:right;font-family:var(--mono)}
tr:hover td{background:rgba(56,189,248,.04)}
.mono{font-family:var(--mono);font-size:12px}.muted{color:var(--muted)}
.prov{background:#0a0f18;border:1px dashed var(--border);border-radius:8px;padding:14px;font-family:var(--mono);font-size:11px;color:var(--muted);word-break:break-all}
.controls{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}
input,select{background:var(--panel);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px 10px;font-size:13px}
@media print{body{background:#fff;color:#111}.card,.kpi,.prov{border-color:#ccc;background:#fff}a{color:#111}}
""".strip()


def esc(v: Any) -> str:
    return html.escape(str(v if v is not None else "n/a"))


def badge_cls(label: str) -> str:
    u = label.upper()
    if u in ("PASS", "OUTPERFORM", "OVERWEIGHT_CREDIT"):
        return "badge b-pass"
    if u in ("HOLD", "MARKET_PERFORM", "NEUTRAL"):
        return "badge b-hold"
    if u in ("FAIL", "UNDERPERFORM"):
        return "badge b-fail"
    return "badge b-obs"


def fmt_num(v: Any, prefix: str = "", suffix: str = "", digits: int = 2) -> str:
    if v is None:
        return "n/a"
    try:
        return f"{prefix}{float(v):,.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return esc(v)


def svg_football_field(model: dict[str, Any]) -> str:
    m = model["market_observed"]
    v = model["valuation_calculated"]
    points = [
        ("52W Range", m.get("fifty_two_week_low") or 0.0, m.get("fifty_two_week_high") or 0.0, "#475569"),
        ("Bear / Bull", v.get("bear_target_price") or 0.0, v.get("bull_target_price") or 0.0, "#38bdf8"),
    ]
    markers = [
        ("Live", m.get("price") or 0.0, "#f59e0b"),
        ("DCF", v.get("dcf_implied_price"), "#10b981"),
        ("Comps", v.get("comps_implied_price"), "#a78bfa"),
        ("Target", v.get("target_price") or 0.0, "#38bdf8"),
    ]
    vals = [x for _, lo, hi, _ in points for x in (lo, hi) if x and x > 0] + [x for _, x, _ in markers if x and x > 0]
    if not vals:
        return ""
    vmin, vmax = min(vals) * 0.88, max(vals) * 1.12
    span = max(1.0, vmax - vmin)

    def sx(val: float) -> float:
        return 110.0 + ((val - vmin) / span) * 480.0

    rows = []
    for idx, (lbl, lo, hi, col) in enumerate(points):
        y = 26 + idx * 34
        x1, x2 = sx(lo), sx(hi)
        rows.append(
            f'<text x="10" y="{y+13}" fill="#8b9bb4" font-size="11" font-family="monospace">{esc(lbl)}</text>'
            f'<rect x="{x1:.1f}" y="{y}" width="{max(4.0, x2-x1):.1f}" height="18" rx="4" fill="{col}" opacity="0.55"/>'
            f'<text x="{x1:.1f}" y="{y-4}" fill="#cbd5e1" font-size="10" font-family="monospace">${lo:.0f}</text>'
            f'<text x="{x2:.1f}" y="{y-4}" fill="#cbd5e1" font-size="10" font-family="monospace" text-anchor="end">${hi:.0f}</text>'
        )
    y_m = 104
    for lbl, val, col in markers:
        if val is None or val <= 0:
            continue
        x = sx(val)
        rows.append(
            f'<line x1="{x:.1f}" y1="18" x2="{x:.1f}" y2="96" stroke="{col}" stroke-width="2" stroke-dasharray="3,2"/>'
            f'<circle cx="{x:.1f}" cy="{y_m}" r="4.5" fill="{col}"/>'
            f'<text x="{x:.1f}" y="{y_m+16}" fill="{col}" font-size="10" font-family="monospace" text-anchor="middle">{esc(lbl)} ${val:.0f}</text>'
        )
    return (
        '<svg viewBox="0 0 640 132" width="100%" style="max-width:680px;display:block;margin:8px 0" '
        'role="img" aria-label="Valuation Football Field">'
        '<rect width="640" height="132" rx="8" fill="#0a0f18" stroke="#223049"/>'
        + "".join(rows)
        + "</svg>"
    )


def svg_revenue_bars(history: list[dict[str, Any]]) -> str:
    if not history:
        return '<p class="muted">Multi-year revenue series pending additional 10-K periods.</p>'
    max_v = max((h["revenue_usd_m"] for h in history), default=1.0) or 1.0
    bars = []
    w = 92
    for idx, h in enumerate(history[-4:]):
        val = h["revenue_usd_m"]
        bh = max(4.0, (val / max_v) * 90.0)
        x = 36 + idx * (w + 26)
        y = 112 - bh
        bars.append(
            f'<rect x="{x}" y="{y:.1f}" width="{w}" height="{bh:.1f}" rx="4" fill="#38bdf8" opacity="0.8"/>'
            f'<text x="{x+w/2:.1f}" y="{y-6:.1f}" fill="#e6edf7" font-size="11" font-family="monospace" text-anchor="middle">${val/1000:.1f}B</text>'
            f'<text x="{x+w/2:.1f}" y="128" fill="#8b9bb4" font-size="10" font-family="monospace" text-anchor="middle">{esc(h["period_end"][:7])}</text>'
        )
    return (
        '<svg viewBox="0 0 500 140" width="100%" style="max-width:520px;display:block;margin:8px 0" role="img" aria-label="Historical Revenue">'
        '<rect width="500" height="140" rx="8" fill="#0a0f18" stroke="#223049"/>'
        + "".join(bars)
        + "</svg>"
    )


def render_ic_deck_html(model: dict[str, Any]) -> str:
    tkr = model["ticker"]
    m = model["market_observed"]
    f = model["fundamentals_observed"]
    u = f["usd_millions"]
    c = model["credit_calculated"]
    v = model["valuation_calculated"]
    p = model["provenance"]

    sens_rows = ""
    for row in v.get("sensitivity_grid", []):
        row_lbl = f"WACC {row['wacc_pct']}%" if "wacc_pct" in row else f"Ke {row['ke_pct']}%"
        cells = "".join(f'<td class="num">{fmt_num(val, "$")}</td>' for val in row["prices"].values())
        sens_rows += f"<tr><td class='mono'>{esc(row_lbl)}</td>{cells}</tr>"
    sens_hdrs = ""
    if v.get("sensitivity_grid"):
        sens_hdrs = "".join(f"<th class='num'>{esc(k)}</th>" for k in v["sensitivity_grid"][0]["prices"].keys())

    deck_css = BASE_CSS + """
.deck-bar{position:sticky;top:0;z-index:10;background:#0a0f18;border-bottom:1px solid var(--border);padding:10px 20px;display:flex;justify-content:space-between;align-items:center;gap:12px}
.slide{max-width:1060px;min-height:560px;margin:24px auto;background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:34px 40px;display:none;flex-direction:column;justify-content:space-between}
.slide.active{display:flex}
.btn{background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 12px;cursor:pointer;font-family:var(--mono);font-size:12px}
.btn:hover{border-color:var(--accent)}
@media print{.deck-bar{display:none}.slide{display:flex!important;page-break-after:always;margin:0;border:none;min-height:92vh}}
"""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(tkr)} — ADAM Institutional IC Deck</title>
<style>{deck_css}</style>
</head>
<body>
<div class="deck-bar">
  <span class="brand">ADAM OS // IC PRESENTATION · {esc(tkr)} ({esc(model['sector'])})</span>
  <div style="display:flex;gap:8px;align-items:center">
    <a class="btn" href="../index.html">Coverage Hub</a>
    <a class="btn" href="../reports/{esc(tkr)}_report.html">Full Report</a>
    <button class="btn" id="prev">← Prev</button>
    <span class="mono muted" id="counter">1 / 6</span>
    <button class="btn" id="next">Next →</button>
    <button class="btn" onclick="window.print()">Print / PDF</button>
  </div>
</div>

<section class="slide active">
  <div>
    <div class="brand">INVESTMENT COMMITTEE DOSSIER · {esc(model['as_of'][:10])}</div>
    <h1 style="font-size:38px;margin-top:14px">{esc(model['entity_name'])} ({esc(tkr)})</h1>
    <p class="sub">{esc(model['sector'])} · Tier: {esc(model['credit_tier'])} · CIK {esc(model['cik'])}</p>
    <div style="display:flex;gap:10px;margin:18px 0">
      <span class="{badge_cls(v['recommendation'])}">{esc(v['recommendation'])}</span>
      <span class="badge b-obs">Shadow Rating: {esc(c['shadow_rating'])}</span>
      <span class="{badge_cls(model['layer0_gate']['status'])}">Layer 0: {esc(model['layer0_gate']['status'])}</span>
    </div>
    <div class="grid" style="margin-top:26px">
      <div class="kpi"><div class="lbl">Live Price [OBSERVED]</div><div class="val">{fmt_num(m['price'], '$')}</div></div>
      <div class="kpi"><div class="lbl">Target Price [CALC]</div><div class="val">{fmt_num(v['target_price'], '$')}</div></div>
      <div class="kpi"><div class="lbl">Implied Upside</div><div class="val">{fmt_num(v['upside_pct'], suffix='%', digits=1)}</div></div>
      <div class="kpi"><div class="lbl">1Y Shadow PD</div><div class="val">{fmt_num(c['shadow_pd_1y_bps'], suffix=' bps', digits=0)}</div></div>
    </div>
  </div>
  <div class="mono muted">Deterministic PDIL Engine · Zero-Hallucination Math · Provenance SHA: {esc(p['model_sha256'][:16])}</div>
</section>

<section class="slide">
  <div>
    <div class="brand">SLIDE 2 // EXECUTIVE FINANCIAL SNAPSHOT (SEC EDGAR XBRL)</div>
    <h1>Observed Scale & Profitability</h1>
    <p class="sub">Filing: {esc(f['filing'].get('form', '10-K'))} ended {esc(f['filing'].get('period_end', ''))} (Filed {esc(f['filing'].get('filed', ''))})</p>
    <div class="grid">
      <div class="kpi"><div class="lbl">Market Cap</div><div class="val">{fmt_num(m['market_cap_usd_m']/1000, '$', 'B', 1)}</div></div>
      <div class="kpi"><div class="lbl">Enterprise Value</div><div class="val">{fmt_num(m['enterprise_value_usd_m']/1000, '$', 'B', 1)}</div></div>
      <div class="kpi"><div class="lbl">Revenue (FY)</div><div class="val">{fmt_num(u['revenue']/1000, '$', 'B', 1)}</div></div>
      <div class="kpi"><div class="lbl">EBITDA (FY)</div><div class="val">{fmt_num(u['ebitda']/1000, '$', 'B', 1)}</div></div>
      <div class="kpi"><div class="lbl">EBITDA Margin</div><div class="val">{fmt_num(c['ebitda_margin_pct'], suffix='%', digits=1)}</div></div>
      <div class="kpi"><div class="lbl">Free Cash Flow</div><div class="val">{fmt_num(u['fcf']/1000, '$', 'B', 1)}</div></div>
    </div>
  </div>
  <div class="mono muted">Source: {esc(p['edgar_source_uri'])}</div>
</section>

<section class="slide">
  <div>
    <div class="brand">SLIDE 3 // MULTI-YEAR REVENUE TRAJECTORY</div>
    <h1>Historical Top-Line Scaling</h1>
    <p class="sub">3-Year Revenue CAGR: {fmt_num((f.get('revenue_cagr_3y') or 0)*100, suffix='%', digits=1) if f.get('revenue_cagr_3y') is not None else 'n/a'} · Normalized Y1 Forecast Growth: {fmt_num(v['growth_y1_pct'], suffix='%', digits=1)}</p>
    {svg_revenue_bars(f.get('revenue_history_usd_m', []))}
    <table>
      <thead><tr><th>Metric ($M)</th><th class="num">Value</th><th>Epistemic Tag</th></tr></thead>
      <tbody>
        <tr><td>Operating Income (EBIT)</td><td class="num">{fmt_num(u['operating_income'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
        <tr><td>Net Income</td><td class="num">{fmt_num(u['net_income'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
        <tr><td>Operating Cash Flow</td><td class="num">{fmt_num(u['operating_cash_flow'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
        <tr><td>Capital Expenditures</td><td class="num">{fmt_num(u['capex'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
      </tbody>
    </table>
  </div>
  <div class="mono muted">EDGAR SHA-256: {esc(p['edgar_source_sha256'][:24])}…</div>
</section>

<section class="slide">
  <div>
    <div class="brand">SLIDE 4 // CREDIT RISK, LEVERAGE & COVENANT HEADROOM</div>
    <h1>Balance Sheet & Shadow Rating ({esc(c['shadow_rating'])})</h1>
    <div class="grid">
      <div class="kpi"><div class="lbl">Total Debt</div><div class="val">{fmt_num(u['total_debt']/1000, '$', 'B', 1)}</div></div>
      <div class="kpi"><div class="lbl">Cash & ST Inv.</div><div class="val">{fmt_num(u['cash_and_st_investments']/1000, '$', 'B', 1)}</div></div>
      <div class="kpi"><div class="lbl">Net Leverage</div><div class="val">{fmt_num(c['net_leverage_x'], suffix='x')}</div></div>
      <div class="kpi"><div class="lbl">Interest Coverage</div><div class="val">{fmt_num(c['interest_coverage_x'], suffix='x')}</div></div>
      <div class="kpi"><div class="lbl">Fair Spread / Bench</div><div class="val">{fmt_num(c['fair_spread_bps'], digits=0)} / {fmt_num(c['benchmark_oas_bps'], digits=0)} bps</div></div>
      <div class="kpi"><div class="lbl">Covenant Gate</div><div class="val">{esc(c['covenant_gate'].get('status', 'N/A'))}</div></div>
    </div>
    <p class="sub">Quantitative Credit Score: <strong>{esc(c['credit_score'])} / 100</strong> · LGD Assumption: <strong>{fmt_num(c['lgd_assumed']*100, suffix='%', digits=0)}</strong> · Live 10Y Treasury Anchor: <strong>{fmt_num(m['risk_free_10y_pct'], suffix='%')}</strong></p>
  </div>
  <div class="mono muted">Path-A Covenant Ruleset: example-first-lien-v1 (JSONLogic)</div>
</section>

<section class="slide">
  <div>
    <div class="brand">SLIDE 5 // VALUATION & TARGET PRICE SENSITIVITY</div>
    <h1>{esc(v['methodology'].replace('_', ' '))}</h1>
    {svg_football_field(model)}
    <table>
      <thead><tr><th>Discount / Terminal g</th>{sens_hdrs}</tr></thead>
      <tbody>{sens_rows}</tbody>
    </table>
  </div>
  <div class="mono muted">WACC: {fmt_num(v['wacc_pct'], suffix='%')} · Peer Multiple: {fmt_num(v['peer_multiple'], suffix='x', digits=1)} · Bear/Base/Bull: {fmt_num(v['bear_target_price'], '$')} / {fmt_num(v['target_price'], '$')} / {fmt_num(v['bull_target_price'], '$')}</div>
</section>

<section class="slide">
  <div>
    <div class="brand">SLIDE 6 // GOVERNANCE & W3C PROV-O AUDIT LINEAGE</div>
    <h1>Reproducibility & Verification Record</h1>
    <div class="prov">
      Layer 0 Gate Status : {esc(model['layer0_gate']['status'])} (reasons: {esc(', '.join(model['layer0_gate']['reasons']) or 'none')})<br>
      Model SHA-256       : {esc(p['model_sha256'])}<br>
      SEC EDGAR Source    : {esc(p['edgar_source_uri'])}<br>
      SEC EDGAR SHA-256   : {esc(p['edgar_source_sha256'])}<br>
      Market Quote Source : {esc(p['quote_source_uri'])}<br>
      Market Quote SHA    : {esc(p['quote_source_sha256'])}<br>
      FRED DGS10 SHA-256  : {esc(p['fred_dgs10_sha256'])}<br>
      Formula Engine      : {esc(p['formula_engine'])}
    </div>
  </div>
  <div class="mono muted">Use ← / → arrow keys to navigate slides · Press Print / PDF for 16:9 IC handout</div>
</section>

<script>
(()=>{{const s=[...document.querySelectorAll('.slide')];let i=0;const c=document.getElementById('counter');
function show(n){{i=(n+s.length)%s.length;s.forEach((el,k)=>el.classList.toggle('active',k===i));c.textContent=`${{i+1}} / ${{s.length}}`;}}
document.getElementById('prev').onclick=()=>show(i-1);document.getElementById('next').onclick=()=>show(i+1);
document.addEventListener('keydown',e=>{{if(e.key==='ArrowRight'||e.key===' ')show(i+1);if(e.key==='ArrowLeft')show(i-1);}});}})();
</script>
</body></html>
"""
