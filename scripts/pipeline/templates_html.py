"""Self-contained institutional HTML + inline SVG + interactive slider templates for Stage 3 deliverables.

Zero external CDN dependencies, XSS-escaped, print-to-PDF ready, and dark/obsidian institutional styling.
"""
from __future__ import annotations

import html
from typing import Any

BASE_CSS = """
:root{--bg:var(--adam-bg,#070a0f);--panel:var(--adam-surface,#0e1420);--panel2:var(--adam-surface-2,#131b2b);--border:var(--adam-border,#223049);--text:var(--adam-text,#e6edf7);--muted:var(--adam-muted,#8b9bb4);
--accent:var(--adam-accent,#38bdf8);--green:var(--adam-green,#10b981);--amber:var(--adam-amber,#f59e0b);--red:var(--adam-red,#ef4444);--purple:var(--adam-purple,#a78bfa);--mono:'JetBrains Mono',ui-monospace,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.55 var(--adam-font-body,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif)}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1260px;margin:0 auto;padding:24px 20px 64px}
.topbar{display:flex;flex-wrap:wrap;gap:12px;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border);padding-bottom:14px;margin-bottom:22px}
.brand{font-family:var(--mono);font-size:12px;letter-spacing:.08em;color:var(--accent);text-transform:uppercase}
.nav{display:flex;flex-wrap:wrap;gap:14px;font-size:13px}
h1{margin:0 0 6px;font-size:26px;letter-spacing:-.02em;color:var(--text)}h2{margin:22px 0 10px;font-size:15px;color:var(--text);border-bottom:1px solid var(--border);padding-bottom:6px;text-transform:uppercase;letter-spacing:.05em;font-family:var(--mono)}
.sub{color:var(--muted);font-size:13px;margin:0 0 14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px;margin:14px 0}
.kpi{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:12px 14px}
.kpi .lbl{font-size:11px;color:var(--muted);text-transform:uppercase;font-family:var(--mono);letter-spacing:.04em}
.kpi .val{font-size:19px;font-weight:700;margin-top:4px;font-family:var(--mono);color:var(--text)}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:18px;margin:14px 0}
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-family:var(--mono);font-size:11px;font-weight:600;white-space:nowrap}
.b-pass,.b-out{background:rgba(16,185,129,.15);color:var(--green);border:1px solid rgba(16,185,129,.35)}
.b-hold,.b-mkt{background:rgba(245,158,11,.15);color:var(--amber);border:1px solid rgba(245,158,11,.35)}
.b-fail,.b-und{background:rgba(239,68,68,.15);color:var(--red);border:1px solid rgba(239,68,68,.35)}
.b-obs{background:rgba(56,189,248,.14);color:var(--accent);border:1px solid rgba(56,189,248,.3)}
.b-purp{background:rgba(167,139,250,.15);color:var(--purple);border:1px solid rgba(167,139,250,.35)}
table{width:100%;border-collapse:collapse;font-size:13px;margin:8px 0}
th,td{padding:8px 10px;border-bottom:1px solid var(--border);text-align:left;vertical-align:top;color:var(--text)}
th{font-family:var(--mono);font-size:11px;text-transform:uppercase;color:var(--muted);background:var(--panel2)}
td.num,th.num{text-align:right;font-family:var(--mono)}
tr:hover td{background:rgba(56,189,248,.05)}
.mono{font-family:var(--mono);font-size:12px}.muted{color:var(--muted)}
.prov{background:var(--panel2);border:1px dashed var(--border);border-radius:8px;padding:14px;font-family:var(--mono);font-size:11px;color:var(--muted);word-break:break-all}
.controls{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}
input,select{background:var(--panel);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px 10px;font-size:13px}
.sandbox-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:12px 0}
.sl-box{background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:10px 12px}
.sl-box label{display:flex;justify-content:space-between;font-family:var(--mono);font-size:11px;color:var(--muted);margin-bottom:6px}
.sl-box input[type=range]{width:100%;padding:0;accent-color:var(--accent)}
.btn{background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 12px;cursor:pointer;font-family:var(--mono);font-size:12px}
.btn:hover{border-color:var(--accent);text-decoration:none}
@media print{body{background:#fff;color:#111}.card,.kpi,.prov{border-color:#ccc;background:#fff}a{color:#111}}
""".strip()


def esc(v: Any) -> str:
    return html.escape(str(v if v is not None else "n/a"))


def badge_cls(label: str) -> str:
    u = str(label or "").upper()
    if u in ("PASS", "OUTPERFORM", "OVERWEIGHT_CREDIT", "SAFE", "RECONCILED", "CONSTRUCTIVE", "RISING_STAR_CANDIDATE", "CREDIT_FORTRESS_VS_EQUITY_DISCOUNT", "POSITIVE", "IN_LINE_WITH_AGENCY", "ALIGNED", "HIGH"):
        return "badge b-pass"
    if u in ("HOLD", "MARKET_PERFORM", "NEUTRAL", "GREY", "WATCH", "RECONCILED_CAPTIVE_FINANCE", "CONTESTED_RECONCILED", "CAUTIOUS_VS_AGENCY", "MODEL_DIVERGENCE_HITL", "BB", "MEDIUM", "REVIEW_HITL"):
        return "badge b-hold"
    if u in ("FAIL", "UNDERPERFORM", "DISTRESS", "RED_FLAG", "FALLEN_ANGEL_RISK", "EQUITY_EUPHORIA_VS_CREDIT_STRESS", "NEGATIVE", "CCC", "B"):
        return "badge b-fail"
    if u in ("CATALYST", "IG"):
        return "badge b-purp"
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
    st = v.get("street_consensus", {})
    points = [
        ("52W Range", m.get("fifty_two_week_low") or 0.0, m.get("fifty_two_week_high") or 0.0, "#64748b"),
        ("ADAM Bear/Bull", v.get("bear_target_price") or 0.0, v.get("bull_target_price") or 0.0, "var(--accent,#38bdf8)"),
    ]
    if st.get("target_low") and st.get("target_high"):
        points.append(("Street Range", float(st["target_low"]), float(st["target_high"]), "var(--purple,#a78bfa)"))
    markers = [
        ("Live", m.get("price") or 0.0, "var(--amber,#f59e0b)"),
        ("DCF", v.get("dcf_10y_price"), "var(--green,#10b981)"),
        ("Comps", v.get("comps_price"), "#6366f1"),
        ("Street", st.get("target_mean"), "var(--purple,#a78bfa)"),
        ("ADAM", v.get("target_price") or 0.0, "var(--accent,#38bdf8)"),
    ]
    vals = [x for _, lo, hi, _ in points for x in (lo, hi) if x and x > 0] + [x for _, x, _ in markers if x and x > 0]
    if not vals:
        return ""
    vmin, vmax = min(vals) * 0.88, max(vals) * 1.12
    span = max(1.0, vmax - vmin)

    def sx(val: float) -> float:
        return 125.0 + ((val - vmin) / span) * 475.0

    rows = []
    for idx, (lbl, lo, hi, col) in enumerate(points):
        y = 24 + idx * 30
        x1, x2 = sx(lo), sx(hi)
        rows.append(
            f'<text x="10" y="{y+13}" fill="var(--muted,#8b9bb4)" font-size="11" font-family="monospace">{esc(lbl)}</text>'
            f'<rect x="{x1:.1f}" y="{y}" width="{max(4.0, x2-x1):.1f}" height="16" rx="4" fill="{col}" opacity="0.55"/>'
            f'<text x="{x1:.1f}" y="{y-4}" fill="var(--text,#cbd5e1)" font-size="10" font-family="monospace">${lo:.0f}</text>'
            f'<text x="{x2:.1f}" y="{y-4}" fill="var(--text,#cbd5e1)" font-size="10" font-family="monospace" text-anchor="end">${hi:.0f}</text>'
        )
    y_m = 24 + len(points) * 30 + 12
    h = y_m + 34
    for idx, (lbl, val, col) in enumerate(markers):
        if val is None or val <= 0:
            continue
        x = sx(val)
        y_txt = y_m + (14 if idx % 2 == 0 else 26)
        rows.append(
            f'<line x1="{x:.1f}" y1="16" x2="{x:.1f}" y2="{y_m-6}" stroke="{col}" stroke-width="1.8" stroke-dasharray="3,2"/>'
            f'<circle cx="{x:.1f}" cy="{y_m}" r="4" fill="{col}"/>'
            f'<text x="{x:.1f}" y="{y_txt}" fill="{col}" font-size="9.5" font-family="monospace" text-anchor="middle">{esc(lbl)} ${val:.0f}</text>'
        )
    return (
        f'<svg viewBox="0 0 650 {h}" width="100%" style="max-width:720px;display:block;margin:8px 0" '
        'role="img" aria-label="Valuation Football Field">'
        f'<rect width="650" height="{h}" rx="8" fill="var(--panel2,#0a0f18)" stroke="var(--border,#223049)"/>'
        + "".join(rows) + "</svg>"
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
            f'<rect x="{x}" y="{y:.1f}" width="{w}" height="{bh:.1f}" rx="4" fill="var(--accent,#38bdf8)" opacity="0.82"/>'
            f'<text x="{x+w/2:.1f}" y="{y-6:.1f}" fill="var(--text,#e6edf7)" font-size="11" font-family="monospace" text-anchor="middle">${val/1000:.1f}B</text>'
            f'<text x="{x+w/2:.1f}" y="128" fill="var(--muted,#8b9bb4)" font-size="10" font-family="monospace" text-anchor="middle">{esc(h["period_end"][:7])}</text>'
        )
    return (
        '<svg viewBox="0 0 500 140" width="100%" style="max-width:520px;display:block;margin:8px 0" role="img" aria-label="Historical Revenue">'
        '<rect width="500" height="140" rx="8" fill="var(--panel2,#0a0f18)" stroke="var(--border,#223049)"/>'
        + "".join(bars) + "</svg>"
    )


def render_interactive_sandbox(model: dict[str, Any]) -> str:
    """Zero-backend live JS sensitivity sliders recalculating Target Price, Upside, Stance & Rating."""
    m = model["market_observed"]
    v = model["valuation_calculated"]
    c = model["credit_calculated"]
    px = float(m.get("price") or 1.0)
    base_tp = float(v.get("target_price") or px)
    base_wacc = float(v.get("wacc_pct") or 8.5)
    base_g = float(v.get("growth_near_pct") or 4.0)
    base_mult = float(v.get("peer_multiple") or 10.0)
    base_rtg = c.get("shadow_rating", "BBB")
    return f"""
  <div class="card" id="adam-sandbox" data-px="{px:.4f}" data-tp="{base_tp:.4f}" data-wacc="{base_wacc:.2f}" data-g="{base_g:.2f}" data-mult="{base_mult:.2f}" data-rtg="{esc(base_rtg)}">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
      <h2 style="margin:0;border:none;padding:0">Interactive Analyst Sensitivity Sandbox (Live Client-Side)</h2>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button class="btn" type="button" onclick="window.AdamHandoff&&window.AdamHandoff.open()">Handoff Live Slider State ↗</button>
        <a class="btn" href="/adam/fortress-hunt/">Waterfall Simulator</a>
        <button class="btn" type="button" id="sb-reset">Reset to Base Model</button>
      </div>
    </div>
    <p class="sub" style="margin-top:6px">Stress WACC, near-term growth, exit multiple, and qualitative credit notches in real time. All math executes locally in your browser.</p>
    <div class="sandbox-grid">
      <div class="sl-box"><label><span>WACC / Discount Δ</span><strong id="lbl-wacc">0 bps ({base_wacc:.2f}%)</strong></label><input id="sl-wacc" type="range" min="-150" max="150" step="25" value="0"></div>
      <div class="sl-box"><label><span>Near-Term Growth Δ</span><strong id="lbl-g">0 bps ({base_g:.1f}%)</strong></label><input id="sl-g" type="range" min="-300" max="300" step="50" value="0"></div>
      <div class="sl-box"><label><span>Exit Multiple Δ</span><strong id="lbl-mult">0.0x ({base_mult:.1f}x)</strong></label><input id="sl-mult" type="range" min="-2.5" max="2.5" step="0.5" value="0"></div>
      <div class="sl-box"><label><span>Qualitative Rating Δ</span><strong id="lbl-notch">0 notches ({esc(base_rtg)})</strong></label><input id="sl-notch" type="range" min="-2" max="2" step="1" value="0"></div>
    </div>
    <div class="grid" style="margin-bottom:0">
      <div class="kpi"><div class="lbl">Simulated Target Price</div><div class="val" id="out-tp">${base_tp:,.2f}</div></div>
      <div class="kpi"><div class="lbl">Simulated Upside</div><div class="val" id="out-up">{v['upside_pct']:+.1f}%</div></div>
      <div class="kpi"><div class="lbl">Simulated Stance</div><div class="val" id="out-st">{esc(v['recommendation'])}</div></div>
      <div class="kpi"><div class="lbl">Simulated Shadow Rating</div><div class="val" id="out-rtg">{esc(base_rtg)}</div></div>
    </div>
  </div>
  <script>
  (()=>{{
    const L=['AAA','AA+','AA','AA-','A+','A','A-','BBB+','BBB','BBB-','BB+','BB','BB-','B+','B','B-','CCC+','CCC','CCC-'];
    const box=document.getElementById('adam-sandbox'); if(!box) return;
    const px=+box.dataset.px, tp0=+box.dataset.tp, w0=+box.dataset.wacc, g0=+box.dataset.g, m0=+box.dataset.mult;
    const rIdx=Math.max(0,L.indexOf(box.dataset.rtg));
    const sw=document.getElementById('sl-wacc'), sg=document.getElementById('sl-g'), sm=document.getElementById('sl-mult'), sn=document.getElementById('sl-notch');
    function recalc(){{
      const dw=+sw.value, dg=+sg.value, dm=+sm.value, dn=+sn.value;
      document.getElementById('lbl-wacc').textContent=`${{dw>=0?'+':''}}${{dw}} bps (${{(w0+dw/100).toFixed(2)}}%)`;
      document.getElementById('lbl-g').textContent=`${{dg>=0?'+':''}}${{dg}} bps (${{(g0+dg/100).toFixed(1)}}%)`;
      document.getElementById('lbl-mult').textContent=`${{dm>=0?'+':''}}${{dm.toFixed(1)}}x (${{Math.max(2,m0+dm).toFixed(1)}}x)`;
      const nr=L[Math.min(L.length-1,Math.max(0,rIdx-dn))];
      document.getElementById('lbl-notch').textContent=`${{dn>=0?'+':''}}${{dn}} notches (${{nr}})`;
      const fWacc=Math.pow(1/(1+(dw/10000)),9.5);
      const fGrowth=Math.pow(1+(dg/10000),4.5);
      const fMult=Math.max(0.35,(m0+dm)/Math.max(1,m0));
      const fQual=1+(dn*0.035);
      const tp=Math.max(0.25, tp0*(0.55*fWacc*fGrowth + 0.45*fMult)*fQual);
      const up=((tp/px)-1)*100;
      const st=up>=12?'OUTPERFORM':(up<=-10?'UNDERPERFORM':'MARKET_PERFORM');
      document.getElementById('out-tp').textContent='$'+tp.toLocaleString(undefined,{{minimumFractionDigits:2,maximumFractionDigits:2}});
      document.getElementById('out-up').textContent=(up>=0?'+':'')+up.toFixed(1)+'%';
      document.getElementById('out-st').textContent=st;
      document.getElementById('out-rtg').textContent=nr;
    }}
    [sw,sg,sm,sn].forEach(el=>el.addEventListener('input',recalc));
    document.getElementById('sb-reset').onclick=()=>{{sw.value=0;sg.value=0;sm.value=0;sn.value=0;recalc();}};
  }})();
  </script>
"""


def sens_row_label(row: dict[str, Any]) -> str:
    if "wacc_pct" in row:
        return f"WACC {row['wacc_pct']}%"
    if "ke_pct" in row:
        return f"Ke {row['ke_pct']}%"
    if "mult_x" in row:
        return f"EV/EBITDA {row['mult_x']}x"
    return next((f"{k}={v}" for k, v in row.items() if k != "prices"), "Scenario")


def render_ic_deck_html(model: dict[str, Any]) -> str:
    """8-slide 16:9 institutional IC presentation covering Credit Arbitration, Consensus, 8-K/News & Stress."""
    tkr = model["ticker"]
    m, f = model["market_observed"], model["fundamentals_observed"]
    u, c, v, p = f["usd_millions"], model["credit_calculated"], model["valuation_calculated"], model["provenance"]
    cm, rb = c["models"], c["rating_bridge"]
    st, tb = v["street_consensus"], v["target_bridge"]
    qi, rec = model["qualitative_and_intel"], model["reconciliation"]

    sens_hdrs = "".join(f"<th class='num'>{esc(k)}</th>" for k in v["sensitivity_grid"][0]["prices"].keys()) if v.get("sensitivity_grid") else ""
    sens_rows = "".join(
        f"<tr><td class='mono'>{esc(sens_row_label(r))}</td>"
        + "".join(f"<td class='num'>{fmt_num(val, '$')}</td>" for val in r["prices"].values()) + "</tr>"
        for r in v.get("sensitivity_grid", [])
    )
    stress_rows = "".join(
        f"<tr><td class='mono'>{esc(s['scenario_id'])}</td><td>{esc(s['label'])}</td>"
        f"<td class='num'>{fmt_num(s['stressed_net_leverage_x'], suffix='x')}</td>"
        f"<td><span class='{badge_cls(s['stressed_rating'])}'>{esc(s['stressed_rating'])}</span></td>"
        f"<td class='num'>{fmt_num(s['stressed_target_price'], '$')}</td>"
        f"<td class='num'>{fmt_num(s['implied_return_pct'], suffix='%', digits=1)}</td></tr>"
        for s in model.get("stress_scenarios", [])
    )
    ev_rows = "".join(
        f"<tr><td class='mono'>{esc(e['date'])}</td><td><span class='{badge_cls(e['severity'])}'>{esc(e['severity'])}</span></td>"
        f"<td>{esc(e['summary'][:110])}</td></tr>"
        for e in qi.get("sec_8k", {}).get("events_180d", [])[:5]
    ) or "<tr><td colspan='3' class='muted'>No material 8-K events in trailing 180 days.</td></tr>"

    deck_css = BASE_CSS + """
.deck-bar{position:sticky;top:0;z-index:10;background:var(--panel2);border-bottom:1px solid var(--border);padding:10px 20px;display:flex;justify-content:space-between;align-items:center;gap:12px}
.slide{max-width:1080px;min-height:570px;margin:22px auto;background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:32px 38px;display:none;flex-direction:column;justify-content:space-between}
.slide.active{display:flex}
@media print{.deck-bar{display:none}.slide{display:flex!important;page-break-after:always;margin:0;border:none;min-height:92vh}}
"""
    return f"""<!DOCTYPE html><html lang="en" data-theme="obsidian"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(tkr)} — ADAM v30.3 8-Slide Institutional IC Deck</title>
<link rel="stylesheet" href="/adam/shared/ui/adam_tokens.css">
<style>{deck_css}</style></head><body>
<div class="deck-bar">
  <span class="brand">ADAM OS v30.3 // IC PRESENTATION · {esc(tkr)} ({esc(model['sector'])})</span>
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
    <a class="btn" href="../index.html">Coverage Hub (122)</a>
    <a class="btn" href="../reports/{esc(tkr)}_report.html">Full Report</a>
    <a class="btn" href="/adam/sectors/">Sectors</a>
    <button class="btn" id="prev">← Prev</button>
    <span class="mono muted" id="counter">1 / 8</span>
    <button class="btn" id="next">Next →</button>
    <button class="btn" onclick="window.print()">Print / PDF</button>
  </div>
</div>

<section class="slide active"><div>
  <div class="brand">INVESTMENT COMMITTEE DOSSIER · {esc(model['as_of'][:10])} · SIC {esc(model.get('sic'))}</div>
  <h1 style="font-size:36px;margin-top:12px">{esc(model['entity_name'])} ({esc(tkr)})</h1>
  <p class="sub">{esc(model['sector'])} · {esc(model.get('sub_industry') or '')} · Bucket: {esc(c['credit_bucket'])} · CIK {esc(model['cik'])}</p>
  <div style="display:flex;flex-wrap:wrap;gap:8px;margin:14px 0">
    <span class="{badge_cls(v['recommendation'])}">{esc(v['recommendation'])}</span>
    <span class="badge b-obs">ADAM: {esc(c['shadow_rating'])} vs S&amp;P {esc(cm['agency_benchmark']['sp'])}</span>
    <span class="{badge_cls(rb.get('confidence_band','MEDIUM'))}">Confidence: {esc(rb.get('confidence_band','MEDIUM'))}</span>
    <span class="{badge_cls(c['arbitration_signal'])}">{esc(c['arbitration_signal'])}</span>
    <span class="{badge_cls(qi['dislocation']['dislocation_type'])}">{esc(qi['dislocation']['dislocation_type'])}</span>
    <span class="{badge_cls(model['layer0_gate']['status'])}">Layer 0: {esc(model['layer0_gate']['status'])}</span>
  </div>
  <div class="grid" style="margin-top:20px">
    <div class="kpi"><div class="lbl">Live Price [OBS]</div><div class="val">{fmt_num(m['price'], '$')}</div></div>
    <div class="kpi"><div class="lbl">ADAM Target [CALC]</div><div class="val">{fmt_num(v['target_price'], '$')}</div></div>
    <div class="kpi"><div class="lbl">Street Mean [OBS]</div><div class="val">{fmt_num(st.get('target_mean'), '$')}</div></div>
    <div class="kpi"><div class="lbl">Implied Upside</div><div class="val">{fmt_num(v['upside_pct'], suffix='%', digits=1)}</div></div>
    <div class="kpi"><div class="lbl">Merton DD / 1Y PD</div><div class="val">{fmt_num(cm['merton_structural'].get('distance_to_default'), suffix='σ')} / {fmt_num(c['shadow_pd_1y_bps'], digits=0)}bp</div></div>
  </div>
</div><div class="mono muted">Deterministic PDIL v30.3 Engine · 4 Credit Models · Cyclical/Secular Bridge · SHA: {esc(p['model_sha256'][:16])}</div></section>

<section class="slide"><div>
  <div class="brand">SLIDE 2 // OBSERVED FUNDAMENTALS &amp; CROSS-SOURCE RECONCILIATION</div>
  <h1>Scale, Margins &amp; Data Reconciliation</h1>
  <p class="sub">Filing: {esc(f['filing'].get('form','10-K'))} ended {esc(f['filing'].get('period_end',''))} · <span class="{badge_cls(rec['status'])}">{esc(rec['status'])}</span></p>
  <div class="grid">
    <div class="kpi"><div class="lbl">Market Cap</div><div class="val">{fmt_num(m['market_cap_usd_m']/1000, '$', 'B', 1)}</div></div>
    <div class="kpi"><div class="lbl">Enterprise Value</div><div class="val">{fmt_num(m['enterprise_value_usd_m']/1000, '$', 'B', 1)}</div></div>
    <div class="kpi"><div class="lbl">Revenue (FY)</div><div class="val">{fmt_num(u['revenue']/1000, '$', 'B', 1)}</div></div>
    <div class="kpi"><div class="lbl">Reconciled EBITDA</div><div class="val">{fmt_num(u['ebitda']/1000, '$', 'B', 1)}</div></div>
    <div class="kpi"><div class="lbl">Reconciled Debt</div><div class="val">{fmt_num(u['total_debt']/1000, '$', 'B', 1)}</div></div>
    <div class="kpi"><div class="lbl">Free Cash Flow</div><div class="val">{fmt_num(u['fcf']/1000, '$', 'B', 1)}</div></div>
  </div>
  <p class="sub">Reconciliation Notes: {esc(' | '.join(rec.get('notes', [])) or 'SEC EDGAR XBRL & Yahoo Finance consolidated figures aligned within tolerance.')}</p>
</div><div class="mono muted">EDGAR Source: {esc(p['edgar_source_uri'])}</div></section>

<section class="slide"><div>
  <div class="brand">SLIDE 3 // MULTI-YEAR REVENUE TRAJECTORY &amp; CASH CONVERSION</div>
  <h1>Top-Line Scaling &amp; Volatility Profile</h1>
  <p class="sub">3Y CAGR: {fmt_num((f.get('revenue_cagr_3y') or 0)*100, suffix='%', digits=1) if f.get('revenue_cagr_3y') is not None else 'n/a'} · 1Y Realized Vol: {fmt_num((m.get('vol_1y_ann') or 0)*100, suffix='%', digits=1)} · Realized Beta: {fmt_num(m.get('beta_1y_realized'))}</p>
  {svg_revenue_bars(f.get('revenue_history_usd_m', []))}
  <table><thead><tr><th>Metric ($M)</th><th class="num">Value</th><th>Epistemic</th></tr></thead><tbody>
    <tr><td>Operating Income (EBIT)</td><td class="num">{fmt_num(u['operating_income'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
    <tr><td>Net Income</td><td class="num">{fmt_num(u['net_income'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
    <tr><td>Free Cash Flow / Interest Expense</td><td class="num">{fmt_num(u['fcf'], '$', digits=1)} / {fmt_num(u['interest_expense'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
    <tr><td>Cash / Total Assets</td><td class="num">{fmt_num(u['cash'], '$', digits=1)} / {fmt_num(u['total_assets'], '$', digits=1)}</td><td><span class="badge b-obs">OBSERVED</span></td></tr>
  </tbody></table>
</div><div class="mono muted">EDGAR SHA-256: {esc(p['edgar_source_sha256'][:24])}…</div></section>

<section class="slide"><div>
  <div class="brand">SLIDE 4 // 4-MODEL CREDIT ARBITRATION &amp; CYCLICAL/SECULAR RATING BRIDGE</div>
  <h1>ADAM {esc(c['shadow_rating'])} vs. S&amp;P {esc(cm['agency_benchmark']['sp'])} / Moody's {esc(cm['agency_benchmark']['moodys'])}</h1>
  <table><thead><tr><th>Credit Model</th><th>Signal / Output</th><th>Implied Rating</th></tr></thead><tbody>
    <tr><td>Model A: S&amp;P 6×6 BRP×FRP Matrix</td><td>BRP={esc(cm['sp_anchor']['brp'])} (CICRA {esc(cm['sp_anchor']['cicra'])}) · FRP={esc(cm['sp_anchor']['frp'])} · Net Lev {fmt_num(c['net_leverage_x'], suffix='x')}</td><td><span class="badge b-obs">{esc(cm['sp_anchor']['anchor_rating'])}</span></td></tr>
    <tr><td>Model B: Altman Z''-Score</td><td>Z'' = {fmt_num(cm['altman_z'].get('z_score'))} · Zone: <span class="{badge_cls(cm['altman_z']['zone'])}">{esc(cm['altman_z']['zone'])}</span></td><td><span class="badge b-obs">{esc(cm['altman_z'].get('implied_rating') or 'N/A')}</span></td></tr>
    <tr><td>Model C: Merton / KMV Structural</td><td>DD = {fmt_num(cm['merton_structural'].get('distance_to_default'), suffix='σ')} · 1Y EDF = {fmt_num(cm['merton_structural'].get('edf_1y_bps'), suffix=' bps', digits=0)}</td><td><span class="badge b-obs">{esc(cm['merton_structural'].get('implied_rating') or 'N/A')}</span></td></tr>
    <tr><td>Model D: Agency &amp; FRED OAS ({esc(c['benchmark_oas_series'])})</td><td>Fair {fmt_num(c['fair_spread_bps'], digits=0)} bps vs OAS {fmt_num(c['benchmark_oas_bps'], digits=0)} bps · Outlook: {esc(cm['agency_benchmark']['outlook'])}</td><td><span class="badge b-purp">{esc(cm['agency_benchmark']['sp'])}</span></td></tr>
  </tbody></table>
  <p class="sub"><strong>Rating Bridge:</strong> Anchor <code>{esc(rb['quant_anchor'])}</code> → Merton <code>{rb['merton_market_adj']:+d}</code> → Altman <code>{rb['altman_distress_adj']:+d}</code> → Cyclical <code>{rb.get('cyclicality_adj',0):+d}</code> → Secular <code>{rb.get('secular_trend_adj',0):+d}</code> → Policy/LMT <code>{rb.get('policy_lmt_adj',0):+d}</code> → Qual <code>{rb['qualitative_overlay_adj']:+d}</code> → 8-K/News <code>{rb['sec_8k_news_adj']:+d}</code> = <strong>{esc(rb['final_adam_rating'])}</strong> (Confidence: {esc(rb.get('confidence_band','MEDIUM'))})</p>
</div><div class="mono muted">Arbitration Signal: {esc(c['arbitration_signal'])} · HITL Divergence Flag: {esc(c['hitl_divergence_flag'])}</div></section>

<section class="slide"><div>
  <div class="brand">SLIDE 5 // MULTI-METHOD VALUATION, STREET CONSENSUS &amp; REVERSE-DCF</div>
  <h1>{esc(v['methodology'].replace('_', ' '))}</h1>
  {svg_football_field(model)}
  <p class="sub"><strong>Target Bridge:</strong> Quant Intrinsic {fmt_num(tb['quant_intrinsic_price'], '$')} → Qual Overlay {tb['qualitative_overlay_pct']:+.1f}% → News {tb['news_sentiment_pct']:+.1f}% = <strong>{fmt_num(tb['final_adam_target'], '$')}</strong> · Reverse-DCF Implied FCF CAGR: <strong>{fmt_num(v.get('reverse_dcf_implied_cagr_pct'), suffix='%', digits=1)}</strong></p>
  <p class="sub"><strong>Street Consensus ({esc(st.get('analyst_count') or 0)} analysts):</strong> {esc(st.get('variance_attribution'))}</p>
  <table><thead><tr><th>Discount / Terminal g</th>{sens_hdrs}</tr></thead><tbody>{sens_rows}</tbody></table>
</div><div class="mono muted">WACC {fmt_num(v['wacc_pct'], suffix='%')} · Peer Multiple {fmt_num(v['peer_multiple'], suffix='x', digits=1)} · Bear/Base/Bull {fmt_num(v['bear_target_price'],'$')} / {fmt_num(v['target_price'],'$')} / {fmt_num(v['bull_target_price'],'$')}</div></section>

<section class="slide"><div>
  <div class="brand">SLIDE 6 // QUALITATIVE OVERLAYS, SEC 8-K MATERIAL EVENTS &amp; NEWS</div>
  <h1>Moat, Policy, Idiosyncratic Catalysts &amp; Sentiment</h1>
  <div class="grid">
    <div class="kpi"><div class="lbl">Moat Assessment</div><div class="val" style="font-size:13px">{esc(qi['overlay']['moat'])}</div></div>
    <div class="kpi"><div class="lbl">Financial Policy</div><div class="val" style="font-size:13px">{esc(qi['overlay']['policy'])}</div></div>
    <div class="kpi"><div class="lbl">Key Catalyst / Risk</div><div class="val" style="font-size:13px">{esc(qi['overlay']['catalyst'])}</div></div>
    <div class="kpi"><div class="lbl">News Sentiment</div><div class="val" style="font-size:15px">{esc(qi['news']['sentiment_label'])} ({qi['news']['sentiment_score']:+.2f})</div></div>
  </div>
  <table><thead><tr><th>8-K Date</th><th>Severity</th><th>Material Filing Summary (180d)</th></tr></thead><tbody>{ev_rows}</tbody></table>
</div><div class="mono muted">Bounded Qualitative Overlay: Credit {qi['overlay']['credit_notch_adj']:+d} notches (cap ±2) · Valuation {qi['overlay']['valuation_overlay_pct']:+.1f}% (cap ±15%)</div></section>

<section class="slide"><div>
  <div class="brand">SLIDE 7 // 5-SCENARIO MACRO &amp; SUPPLY-CHAIN CREDIT STRESS MATRIX</div>
  <h1>Rates, Recession, Refi Wall &amp; Supply-Chain Shock Impact</h1>
  <table><thead><tr><th>Scenario</th><th>Macro Shock</th><th class="num">Stressed Lev</th><th>Rating</th><th class="num">Stressed TP</th><th class="num">Return</th></tr></thead><tbody>{stress_rows}</tbody></table>
  <p class="sub">Dislocation Assessment: <span class="{badge_cls(qi['dislocation']['dislocation_type'])}">{esc(qi['dislocation']['dislocation_type'])}</span> — {esc(qi['dislocation']['rationale'])}</p>
</div><div class="mono muted">Distressed Waterfall 1L Recovery: {fmt_num((v.get('distressed_waterfall') or {}).get('first_lien_recovery_pct'), suffix='%', digits=0)} · Unsecured Recovery: {fmt_num((v.get('distressed_waterfall') or {}).get('unsecured_recovery_pct'), suffix='%', digits=0)}</div></section>

<section class="slide"><div>
  <div class="brand">SLIDE 8 // GOVERNANCE &amp; W3C PROV-O CRYPTOGRAPHIC LINEAGE</div>
  <h1>Reproducibility &amp; Audit Record</h1>
  <div class="prov">
    Layer 0 Gate Status : {esc(model['layer0_gate']['status'])} (reasons: {esc(', '.join(model['layer0_gate']['reasons']) or 'none')})<br>
    Model SHA-256       : {esc(p['model_sha256'])}<br>
    SEC EDGAR Source    : {esc(p['edgar_source_uri'])} (SHA={esc(p['edgar_source_sha256'][:24])}…)<br>
    Market Quote Source : {esc(p['quote_source_uri'])} (SHA={esc(p['quote_source_sha256'][:24])}…)<br>
    FRED DGS10 SHA-256  : {esc(p['fred_dgs10_sha256'])}<br>
    Formula Engine      : {esc(p['formula_engine'])}
  </div>
</div><div class="mono muted">Use ← / → arrow keys to navigate slides · Press Print / PDF for 16:9 IC handout</div></section>

<script>(()=>{{const s=[...document.querySelectorAll('.slide')];let i=0;const c=document.getElementById('counter');
function show(n){{i=(n+s.length)%s.length;s.forEach((el,k)=>el.classList.toggle('active',k===i));c.textContent=`${{i+1}} / ${{s.length}}`;}}
document.getElementById('prev').onclick=()=>show(i-1);document.getElementById('next').onclick=()=>show(i+1);
document.addEventListener('keydown',e=>{{if(e.key==='ArrowRight'||e.key===' ')show(i+1);if(e.key==='ArrowLeft')show(i-1);}});}})();</script>
</body></html>"""
