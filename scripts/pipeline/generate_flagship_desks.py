#!/usr/bin/env python3
"""Stage 3B Flagship Desk Generator: Overhauls & live-hydrates Fortress & Hunt, Market Mayhem,
ADAM Daily Morning Briefing, and the Unified Field Guide / FAQ directly from Stage 1/1B/2 data.

    python3 scripts/pipeline/generate_flagship_desks.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import flagship_guide_md as guide_mod  # noqa: E402
import templates_html as tpl  # noqa: E402

MODELS_DIR = REPO_ROOT / "data" / "models"
SNAPSHOTS_DIR = REPO_ROOT / "data" / "market_snapshots"
INTEL_DIR = REPO_ROOT / "data" / "intel"
PUBLIC_DIR = REPO_ROOT / "public"
DOCS_DIR = REPO_ROOT / "docs"


def _spread_and_curve_svgs(ms: dict[str, Any]) -> tuple[str, str]:
    curve_pts = [(k, ms.get(k, {}).get("value", 0.0)) for k in ("SOFR", "DGS2", "DGS10", "DGS30")]
    max_y = max((v for _, v in curve_pts), default=6.0) or 6.0
    poly = " ".join(f"{55 + i * 135},{118 - (v / max_y) * 86:.1f}" for i, (_, v) in enumerate(curve_pts))
    dots = "".join(
        f'<circle cx="{55 + i * 135}" cy="{118 - (v / max_y) * 86:.1f}" r="4.5" fill="#38bdf8"/>'
        f'<text x="{55 + i * 135}" y="{107 - (v / max_y) * 86:.1f}" fill="#e6edf7" font-size="11" font-family="monospace" text-anchor="middle">{v:.2f}%</text>'
        f'<text x="{55 + i * 135}" y="135" fill="#8b9bb4" font-size="10.5" font-family="monospace" text-anchor="middle">{k}</text>'
        for i, (k, v) in enumerate(curve_pts)
    )
    curve_svg = (
        '<svg viewBox="0 0 515 148" width="100%" role="img" aria-label="Live FRED Treasury Curve">'
        '<rect width="515" height="148" rx="8" fill="#0a0f18" stroke="#223049"/>'
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{poly}"/>{dots}</svg>'
    )
    sp_pts = [
        ("IG OAS", (ms.get("BAMLC0A0CM", {}).get("value") or 0) * 100, "#38bdf8"),
        ("BB OAS", (ms.get("BAMLH0A1HYBB", {}).get("value") or 0) * 100, "#10b981"),
        ("HY OAS", (ms.get("BAMLH0A0HYM2", {}).get("value") or 0) * 100, "#f59e0b"),
        ("B OAS", (ms.get("BAMLH0A2HYB", {}).get("value") or 0) * 100, "#fb923c"),
        ("CCC OAS", (ms.get("BAMLH0A3HYC", {}).get("value") or 0) * 100, "#ef4444"),
    ]
    max_s = max((v for _, v, _ in sp_pts), default=900.0) or 900.0
    bars = "".join(
        f'<rect x="{26+i*98}" y="{115-(v/max_s)*88:.1f}" width="68" height="{max(4,(v/max_s)*88):.1f}" rx="4" fill="{c}" opacity="0.88"/>'
        f'<text x="{60+i*98}" y="{108-(v/max_s)*88:.1f}" fill="#e6edf7" font-size="10.5" font-family="monospace" text-anchor="middle">{v:.0f}bp</text>'
        f'<text x="{60+i*98}" y="133" fill="#8b9bb4" font-size="10" font-family="monospace" text-anchor="middle">{lbl}</text>'
        for i, (lbl, v, c) in enumerate(sp_pts)
    )
    spread_svg = (
        '<svg viewBox="0 0 515 148" width="100%" role="img" aria-label="IG to CCC Credit Spread Decompression">'
        '<rect width="515" height="148" rx="8" fill="#0a0f18" stroke="#223049"/>' + bars + "</svg>"
    )
    return curve_svg, spread_svg


def _render_fortress_hunt(
    summary: dict[str, Any],
    macro: dict[str, Any],
    stress_matrix: dict[str, Any],
) -> str:
    """Overhauled Fortress & Hunt Live Leveraged Credit, Priority Waterfall & Covenant Terminal.

    Preserves PR-05 verified Dec 24 benchmark cards & epistemic attributes checked by test_showcase_overhaul.py.
    """
    ms = macro.get("series", {})
    by_tkr = {r["ticker"]: r for r in summary["issuers"]}
    books = summary.get("model_books", {})
    rec_sc = next((s for s in stress_matrix.get("scenarios", []) if s["scenario_id"] == "RECESSION_SHOCK"), {})

    # Preload compact issuer dataset for the live in-browser Priority Waterfall & Covenant Sandbox
    wf_payload = []
    for r in summary["issuers"]:
        m = json.loads((MODELS_DIR / f"{r['ticker']}.model.json").read_text(encoding="utf-8"))
        u = m["fundamentals_observed"]["usd_millions"]
        wf_payload.append({
            "t": r["ticker"], "n": r["entity_name"][:34], "s": r["sector"], "b": r["credit_bucket"],
            "rtg": r["shadow_rating"], "agy": r.get("agency_sp") or "NR", "px": r["price"],
            "tp": r["target_price"], "ebitda": round(u["ebitda"], 1), "debt": round(u["total_debt"], 1),
            "cash": round(u["cash"], 1), "intExp": round(max(1.0, u["interest_expense"]), 1),
            "shares": round(max(1.0, u["shares"]), 2), "dd": r.get("merton_dd"), "z": r.get("altman_zone"),
            "sha": r["model_sha256"][:16],
        })
    wf_json = json.dumps(wf_payload).replace("</", "<\\/")

    def book_table(title: str, tickers: list[str], badge: str) -> str:
        rows = []
        for t in tickers:
            r = by_tkr.get(t)
            if not r:
                continue
            rows.append(
                f"<tr><td><a href='/adam/coverage/reports/{tpl.esc(t)}_report.html'><strong>{tpl.esc(t)}</strong></a> · {tpl.esc(r['entity_name'][:26])}</td>"
                f"<td><span class='{tpl.badge_cls(r['credit_bucket'])}'>{tpl.esc(r['shadow_rating'])}</span> <span class='muted mono'>({tpl.esc(r.get('agency_sp'))})</span></td>"
                f"<td class='num'>{tpl.fmt_num(r['net_leverage_x'], suffix='x')}</td>"
                f"<td class='num'>{tpl.fmt_num(r.get('merton_dd'), suffix='σ')}</td>"
                f"<td class='num'>{tpl.fmt_num(r['price'],'$')} → {tpl.fmt_num(r['target_price'],'$')}</td>"
                f"<td class='mono'><a href='/adam/coverage/presentations/{tpl.esc(t)}_ic_deck.html'>8-Slide Deck</a></td></tr>"
            )
        return (
            f"<div class='card'><div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px'>"
            f"<h2 style='margin:0;border:none;padding:0'>{tpl.esc(title)}</h2><span class='badge b-obs'>{tpl.esc(badge)}</span></div>"
            f"<div style='overflow-x:auto'><table><thead><tr><th>Issuer</th><th>ADAM (S&amp;P)</th><th class='num'>Net Lev</th>"
            f"<th class='num'>Merton DD</th><th class='num'>Live → Target</th><th>IC Deck</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div></div>"
        )

    opts = "".join(
        f"<option value='{tpl.esc(x['t'])}'{' selected' if x['t']=='CHTR' else ''}>{tpl.esc(x['t'])} — {tpl.esc(x['n'])} ({tpl.esc(x['rtg'])} / {tpl.esc(x['b'])})</option>"
        for x in wf_payload
    )

    return f"""<!DOCTYPE html><html lang="en" data-theme="dark"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Fortress &amp; Hunt — ADAM v30.2 Live Leveraged Credit &amp; Distressed Terminal</title>
<link rel="stylesheet" href="../../shared/ui/adam_tokens.css">
<link rel="stylesheet" href="../../shared/ui/adam_print.css" media="print">
<script src="../../shared/ui/adam_shell.js" defer></script>
<script src="../../shared/ui/adam_handoff.js" defer></script>
<style>{tpl.BASE_CSS}
.fh-tail{{border:1px dashed rgba(248,113,113,.55);background:rgba(248,113,113,.06)}}
</style></head><body>
<div id="adam-shell-mount"></div>
<main id="main-content" class="wrap">
  <div class="brand">FORTRESS &amp; HUNT // LIVE LEVERAGED CREDIT, WATERFALL &amp; COVENANT TERMINAL (v30.2)</div>
  <h1>Fortress &amp; Hunt Credit Underwriting Workbench</h1>
  <p class="sub">Driven live by ADAM Stage 2 v2 (60 IG–CCC issuers · S&amp;P BRP×FRP · Altman Z'' · Merton DD · 4-Scenario Stress) · Updated {tpl.esc(summary['as_of'][:10])}</p>
  <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px">
    <a class="btn" href="/adam/coverage/index.html">60-Issuer Coverage Hub</a>
    <a class="btn" href="/adam/coverage/outlooks/macro_credit_outlook.html">Macro &amp; Stress Outlook</a>
    <a class="btn" href="/adam/workstation/afos_credit_terminal.html">Open Credit Workstation (Offline) →</a>
    <a class="btn" href="/adam/market-mayhem/">Market Mayhem Desk</a>
    <a class="btn" href="/adam/guide/">Methodology &amp; FAQ</a>
    <button class="btn" type="button" id="fh-handoff">Handoff Waterfall State ↗</button>
  </div>

  <div class="grid">
    <div class="kpi"><div class="lbl">US 10Y (Live DGS10)</div><div class="val">{tpl.fmt_num(ms.get('DGS10',{}).get('value'),suffix='%')}</div></div>
    <div class="kpi"><div class="lbl">SOFR Spot</div><div class="val">{tpl.fmt_num(ms.get('SOFR',{}).get('value'),suffix='%')}</div></div>
    <div class="kpi"><div class="lbl">HY / CCC OAS</div><div class="val" style="font-size:16px">{tpl.fmt_num((ms.get('BAMLH0A0HYM2',{}).get('value') or 0)*100,digits=0)} / {tpl.fmt_num((ms.get('BAMLH0A3HYC',{}).get('value') or 0)*100,digits=0)}bp</div></div>
    <div class="kpi"><div class="lbl">Recession Fallen Angels</div><div class="val">{rec_sc.get('fallen_angel_count', 0)} ({tpl.esc(', '.join(rec_sc.get('fallen_angels', [])))})</div></div>
    <div class="kpi"><div class="lbl">Recession Cov. Breaches</div><div class="val">{rec_sc.get('covenant_breach_count', 0)} / {summary['issuer_count']}</div></div>
  </div>

  <section class="card fh-tail" data-epistemic-envelope="STRESS_SIM_TAIL" aria-label="Interactive Priority Waterfall and Covenant Stress Simulator">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
      <h2 style="margin:0;border:none;padding:0">Interactive Priority Waterfall &amp; Covenant Stress Sandbox (60 Live Issuers)</h2>
      <span class="badge b-fail">STRESS_SIM_TAIL · ZERO-BACKEND</span>
    </div>
    <p class="sub" style="margin-top:6px">Select any issuer from the 60-company universe, apply a macro regime shock or custom EBITDA haircut/exit multiple, and inspect live 1L/Unsecured recovery waterfalls and covenant headroom.</p>
    <div class="controls">
      <select id="fh-tkr" style="min-width:280px" aria-label="Select issuer">{opts}</select>
      <select id="fh-sc" aria-label="Select stress scenario">
        <option value="BASE">BASE (0% EBITDA, 0 bps Rates)</option>
        <option value="RATES_PLUS_150">RATES +150 bps (0% EBITDA, +150 bps Debt)</option>
        <option value="RECESSION_SHOCK" selected>RECESSION SHOCK (-20% EBITDA, +200 bps Debt, -1.5x Mult)</option>
        <option value="REFI_CRUNCH">REFI WALL CRUNCH (-12% EBITDA, +250 bps Debt, -1.0x Mult)</option>
      </select>
      <a class="btn" id="fh-rpt-link" href="/adam/coverage/reports/CHTR_report.html">Full Issuer Report →</a>
    </div>
    <div class="sandbox-grid">
      <div class="sl-box"><label><span>Custom EBITDA Haircut</span><strong id="fh-lbl-hc">-20%</strong></label><input id="fh-hc" type="range" min="0" max="50" step="5" value="20"></div>
      <div class="sl-box"><label><span>Exit / Restructuring Multiple</span><strong id="fh-lbl-m">6.5x</strong></label><input id="fh-m" type="range" min="3.5" max="12.0" step="0.5" value="6.5"></div>
      <div class="sl-box"><label><span>1st Lien Share of Total Debt</span><strong id="fh-lbl-1l">55%</strong></label><input id="fh-1l" type="range" min="20" max="90" step="5" value="55"></div>
      <div class="sl-box"><label><span>Refi Rate Shock</span><strong id="fh-lbl-bps">+200 bps</strong></label><input id="fh-bps" type="range" min="0" max="450" step="25" value="200"></div>
    </div>
    <div class="grid" style="margin-bottom:0">
      <div class="kpi"><div class="lbl">Stressed Net Leverage</div><div class="val" id="fh-lev">—</div></div>
      <div class="kpi"><div class="lbl">Stressed Int. Coverage</div><div class="val" id="fh-cov">—</div></div>
      <div class="kpi"><div class="lbl">Covenant Gate (4.5x/2.0x)</div><div class="val" id="fh-gate">—</div></div>
      <div class="kpi"><div class="lbl">1st Lien Recovery</div><div class="val" id="fh-r1">—</div></div>
      <div class="kpi"><div class="lbl">Unsecured Recovery</div><div class="val" id="fh-r2">—</div></div>
      <div class="kpi"><div class="lbl">Implied Equity Stub</div><div class="val" id="fh-eq">—</div></div>
    </div>
  </section>

  {book_table("Book 1: Fortress IG Core (Low Default Risk + Intrinsic Value)", books.get("fortress_ig_core", []), "IG ANCHOR")}
  {book_table("Book 2: Crossover & Rising Star Candidates", books.get("crossover_rising_stars", []), "CROSSOVER")}
  {book_table("Book 3: HY & Distressed Surveillance Watchlist (B / CCC)", books.get("hy_distressed_watch", []), "DISTRESSED WATCH")}

  <section class="card" aria-label="Verified Historical Baseline Reference (Dec 24)" data-epistemic-envelope="LIVE_OBSERVED">
    <h2>Verified Historical Baseline Tape Reference (Dec 24 Audit Anchor)</h2>
    <p class="sub">Preserved as a verifiable cross-period baseline alongside the live FRED tape above (see <a href="/adam/outlook-2027/">2026/2027 Annual Outlook Hub</a>).</p>
    <div class="grid">
      <div class="kpi" data-editorial-tag="[OBSERVED]"><div class="lbl">S&amp;P 500 (Dec 24)</div><div class="val">7,430.93</div></div>
      <div class="kpi" data-editorial-tag="[OBSERVED]"><div class="lbl">Micron MU (Dec 24)</div><div class="val">$760.19</div></div>
      <div class="kpi" data-editorial-tag="[OBSERVED]"><div class="lbl">US 10Y Anchor</div><div class="val">5.04%</div></div>
      <div class="kpi" data-editorial-tag="[OBSERVED]"><div class="lbl">HY OAS Baseline</div><div class="val">355 bps</div></div>
    </div>
    <p class="sub" style="margin-bottom:0">Related surfaces: <a href="/adam/directory/">Surface Directory</a> · <a href="/adam/market-mayhem/">Market Mayhem</a> · <a href="/adam/outlook-2027/">2026/2027 Outlook</a> · <a href="briefs.html">Legacy Briefs Archive</a></p>
  </section>
</main>
<script>(()=>{{
  const DATA={wf_json};
  const byT=Object.fromEntries(DATA.map(x=>[x.t,x]));
  const selT=document.getElementById('fh-tkr'), selS=document.getElementById('fh-sc');
  const slHc=document.getElementById('fh-hc'), slM=document.getElementById('fh-m'), sl1=document.getElementById('fh-1l'), slB=document.getElementById('fh-bps');
  let lastState={{}};
  const PRESETS={{BASE:[0,8.0,0],RATES_PLUS_150:[0,7.5,150],RECESSION_SHOCK:[20,6.5,200],REFI_CRUNCH:[12,7.0,250]}};
  function calc(){{
    const x=byT[selT.value]||DATA[0];
    const hc=+slHc.value, mult=+slM.value, s1=+sl1.value/100, bps=+slB.value;
    document.getElementById('fh-lbl-hc').textContent='-'+hc+'%';
    document.getElementById('fh-lbl-m').textContent=mult.toFixed(1)+'x';
    document.getElementById('fh-lbl-1l').textContent=Math.round(s1*100)+'%';
    document.getElementById('fh-lbl-bps').textContent='+'+bps+' bps';
    document.getElementById('fh-rpt-link').href=`/adam/coverage/reports/${{x.t}}_report.html`;
    const sEbitda=Math.max(1,x.ebitda*(1-hc/100));
    const netDebt=Math.max(0,x.debt-x.cash);
    const lev=netDebt/sEbitda;
    const sInt=x.intExp + (x.debt*0.35)*(bps/10000);
    const cov=sEbitda/Math.max(1,sInt);
    const breach=(lev>4.5||cov<2.0);
    const ev=sEbitda*mult + x.cash;
    const d1=x.debt*s1, d2=Math.max(0,x.debt-d1);
    const r1=d1>0?Math.min(100,(ev/d1)*100):100;
    const rem1=Math.max(0,ev-d1);
    const r2=d2>0?Math.min(100,(rem1/d2)*100):100;
    const eqStub=Math.max(0,ev-x.debt)/x.shares;
    document.getElementById('fh-lev').textContent=lev.toFixed(2)+'x';
    document.getElementById('fh-cov').textContent=cov.toFixed(2)+'x';
    document.getElementById('fh-gate').textContent=breach?'BREACH':'PASS';
    document.getElementById('fh-gate').style.color=breach?'#f87171':'#34d399';
    document.getElementById('fh-r1').textContent=r1.toFixed(0)+'%';
    document.getElementById('fh-r2').textContent=r2.toFixed(0)+'%';
    document.getElementById('fh-eq').textContent='$'+eqStub.toFixed(2);
    lastState={{ticker:x.t,entity:x.n,scenario:selS.value,adamRating:x.rtg,agencySp:x.agy,haircutPct:hc,exitMultipleX:mult,rateShockBps:bps,stressedNetLevX:+lev.toFixed(2),stressedIntCovX:+cov.toFixed(2),covenantGate:breach?'BREACH':'PASS',firstLienRecPct:+r1.toFixed(1),unsecuredRecPct:+r2.toFixed(1),equityStubPrice:+eqStub.toFixed(2),sha256:x.sha}};
  }}
  selS.addEventListener('change',()=>{{const p=PRESETS[selS.value];if(p){{slHc.value=p[0];slM.value=p[1];slB.value=p[2];}}calc();}});
  [selT,slHc,slM,sl1,slB].forEach(el=>el.addEventListener('input',calc));
  calc();
  document.getElementById('fh-handoff').addEventListener('click',()=>{{
    if(window.AdamHandoff) window.AdamHandoff.open({{surface:'Fortress & Hunt Waterfall Sandbox ('+lastState.ticker+')',ticker:lastState.ticker,sha256:lastState.sha256,liveState:lastState,summaryLines:[
      `Issuer: ${{lastState.ticker}} (${{lastState.entity}}) | ADAM ${{lastState.adamRating}} vs S&P ${{lastState.agencySp}}`,
      `Scenario: ${{lastState.scenario}} (EBITDA -${{lastState.haircutPct}}%, Exit ${{lastState.exitMultipleX}}x, Rates +${{lastState.rateShockBps}}bp)`,
      `Waterfall Output: Net Lev ${{lastState.stressedNetLevX}}x | Int Cov ${{lastState.stressedIntCovX}}x | Covenant ${{lastState.covenantGate}} | 1L Rec ${{lastState.firstLienRecPct}}% | Unsec Rec ${{lastState.unsecuredRecPct}}% | Equity Stub $${{lastState.equityStubPrice}}`
    ]}});
  }});
}})();</script>
</body></html>"""


def _render_market_mayhem(
    summary: dict[str, Any],
    macro: dict[str, Any],
    dislocations: dict[str, Any],
    events_intel: dict[str, Any],
    preserved_archive_json: str,
    preserved_prov_block: str,
    preserved_errata_block: str,
) -> str:
    """Overhauled Market Mayhem Live Macro, Volatility & Dislocation Desk.

    Preserves PROV-O JSON-LD, Errata audit trail, and verified historical ../../exports/market_mayhem/*.html links.
    """
    ms = macro.get("series", {})
    vix = float(ms.get("VIXCLS", {}).get("value") or 18.0)
    regime = "STRESSED" if vix >= 25 else ("CAUTIOUS" if vix >= 18 else "CALM")
    slope_2s10s = (float(ms.get("DGS10", {}).get("value") or 0) - float(ms.get("DGS2", {}).get("value") or 0)) * 100
    curve_svg, spread_svg = _spread_and_curve_svgs(ms)

    disl_rows = "".join(
        f"<tr><td><a href='/adam/coverage/reports/{tpl.esc(d['ticker'])}_report.html'><strong>{tpl.esc(d['ticker'])}</strong></a> · {tpl.esc(d['entity_name'][:26])}</td>"
        f"<td><span class='{tpl.badge_cls(d['dislocation_type'])}'>{tpl.esc(d['dislocation_type'])}</span></td>"
        f"<td><span class='badge b-obs'>{tpl.esc(d['shadow_rating'])}</span> / {tpl.esc(d.get('agency_sp'))}</td>"
        f"<td class='num'>{tpl.fmt_num(d.get('merton_dd'), suffix='σ')}</td>"
        f"<td class='num'>{tpl.fmt_num(d.get('adam_target'), '$')} vs {tpl.fmt_num(d.get('street_target'), '$')}</td>"
        f"<td class='num'>{tpl.fmt_num(d.get('upside_pct'), suffix='%', digits=1)}</td></tr>"
        for d in dislocations.get("dislocations", [])[:14]
    )

    alerts = []
    for tkr, info in events_intel.get("issuers", {}).items():
        for ev in info.get("sec_8k", {}).get("events_180d", []):
            if ev.get("severity") in ("RED_FLAG", "WATCH", "CATALYST"):
                alerts.append((ev.get("date", ""), tkr, ev.get("severity", ""), ev.get("summary", "")))
    alerts.sort(reverse=True)
    alert_rows = "".join(
        f"<tr><td class='mono'>{tpl.esc(dt)}</td><td><a href='/adam/coverage/reports/{tpl.esc(tkr)}_report.html'><strong>{tpl.esc(tkr)}</strong></a></td>"
        f"<td><span class='{tpl.badge_cls(sev)}'>{tpl.esc(sev)}</span></td><td>{tpl.esc(sm[:120])}</td></tr>"
        for dt, tkr, sev, sm in alerts[:12]
    ) or "<tr><td colspan='4' class='muted'>No high-severity 8-K events captured.</td></tr>"

    return f"""<!DOCTYPE html><html lang="en" data-theme="dark"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Market Mayhem — ADAM v30.2 Live Macro, Volatility &amp; Credit Dislocation Desk</title>
<link rel="stylesheet" href="../../shared/ui/adam_tokens.css">
<link rel="stylesheet" href="../../shared/ui/adam_print.css" media="print">
<script src="../../shared/ui/adam_shell.js" defer></script>
<script src="../../shared/ui/adam_handoff.js" defer></script>
<style>{tpl.BASE_CSS}
.mm-hero{{border-left:4px solid #ef4444;background:linear-gradient(135deg,rgba(239,68,68,.10),var(--panel) 55%,rgba(56,189,248,.07))}}
.arch-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px;margin-top:10px}}
.arch-card{{background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:10px 12px}}
</style>
{preserved_prov_block}
</head><body>
<div id="adam-shell-mount"></div>
<main id="main-content" class="wrap">
  <section class="card mm-hero">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
      <span class="brand" style="color:#f87171">MARKET MAYHEM // LIVE MACRO, VOLATILITY &amp; CREDIT DISLOCATION DESK (v30.2)</span>
      <span class="{tpl.badge_cls('FAIL' if regime=='STRESSED' else ('HOLD' if regime=='CAUTIOUS' else 'PASS'))}">VOL REGIME: {regime} (VIX {vix:.2f})</span>
    </div>
    <h1 style="margin-top:8px">Market Mayhem Intelligence Desk</h1>
    <p class="sub">Real-time FRED yield curve &amp; IG→CCC spread decompression, live Credit-vs-Equity Dislocation Scanner across 60 issuers, trailing SEC 8-K red-flag radar, and the complete historical dispatch archive · Updated {tpl.esc(summary['as_of'][:10])}</p>
    <div style="display:flex;flex-wrap:wrap;gap:8px">
      <a class="btn" href="/adam/coverage/outlooks/macro_credit_outlook.html">Full Stress Outlook →</a>
      <a class="btn" href="/adam/fortress-hunt/">Fortress &amp; Hunt Terminal</a>
      <a class="btn" href="/adam/daily/">ADAM Daily Briefing</a>
      <a class="btn" href="/adam/api/dislocations.json">Dislocations API JSON</a>
      <a class="btn" href="briefs.html">Daily Briefs Archive</a>
      <button class="btn" type="button" onclick="window.AdamHandoff&&window.AdamHandoff.open()">Handoff Desk Brief ↗</button>
    </div>
  </section>

  <div class="grid">
    <div class="kpi"><div class="lbl">US 10Y / 2s10s Slope</div><div class="val" style="font-size:16px">{tpl.fmt_num(ms.get('DGS10',{}).get('value'),suffix='%')} / {slope_2s10s:+.0f}bp</div></div>
    <div class="kpi"><div class="lbl">CBOE VIX [OBS]</div><div class="val">{vix:.2f}</div></div>
    <div class="kpi"><div class="lbl">IG / BB OAS</div><div class="val" style="font-size:16px">{tpl.fmt_num((ms.get('BAMLC0A0CM',{}).get('value') or 0)*100,digits=0)} / {tpl.fmt_num((ms.get('BAMLH0A1HYBB',{}).get('value') or 0)*100,digits=0)}bp</div></div>
    <div class="kpi"><div class="lbl">B / CCC &amp; Lower OAS</div><div class="val" style="font-size:16px">{tpl.fmt_num((ms.get('BAMLH0A2HYB',{}).get('value') or 0)*100,digits=0)} / {tpl.fmt_num((ms.get('BAMLH0A3HYC',{}).get('value') or 0)*100,digits=0)}bp</div></div>
    <div class="kpi"><div class="lbl">Flagged Dislocations</div><div class="val">{len(dislocations.get('dislocations', []))} / {summary['issuer_count']}</div></div>
  </div>

  <div class="card">
    <h2>Live FRED Treasury Curve &amp; IG→CCC Credit Spread Decompression</h2>
    <p class="sub">How to read this desk: wide CCC–BB basis signals credit-market rationing even when equity indices stay resilient. Compare spread tiers directly against equity-implied optimism below.</p>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px">{curve_svg}{spread_svg}</div>
  </div>

  <div class="card" style="overflow-x:auto">
    <h2>Live Credit-vs-Equity Dislocation Tape (Top 14 Signals)</h2>
    <table><thead><tr><th>Issuer</th><th>Dislocation Signal</th><th>ADAM / S&amp;P</th><th class="num">Merton DD</th><th class="num">ADAM vs Street TP</th><th class="num">Upside</th></tr></thead><tbody>{disl_rows}</tbody></table>
  </div>

  <div class="card" style="overflow-x:auto">
    <h2>Trailing SEC 8-K Material Event &amp; Catalyst Radar</h2>
    <table><thead><tr><th>Date</th><th>Ticker</th><th>Severity</th><th>Filing Item Summary</th></tr></thead><tbody>{alert_rows}</tbody></table>
  </div>

  <div class="card">
    <h2>Historical Market Mayhem Dispatch Archive (Preserved Editions)</h2>
    <div class="controls"><input id="mm-q" type="search" placeholder="Filter historical Market Mayhem dispatches (1987, 2020, 2025, 2026)..." style="min-width:300px;flex:1" aria-label="Search historical dispatches"></div>
    <div class="arch-grid" id="mm-grid"></div>
  </div>

  <details class="card" style="padding:12px 16px">
    <summary style="cursor:pointer;font-family:var(--mono);font-size:12px;color:var(--amber)">Historical Errata, Raw Twin SHA-256 &amp; Track-Record Checkpoints (Click to expand)</summary>
    {preserved_errata_block}
  </details>
</main>
<script>
const newsData = {preserved_archive_json};
(()=>{{
  const grid=document.getElementById('mm-grid'), q=document.getElementById('mm-q');
  function render(list){{
    while(grid.firstChild) grid.removeChild(grid.firstChild);
    list.forEach(item=>{{
      const c=document.createElement('div'); c.className='arch-card';
      const d=document.createElement('div'); d.className='mono muted'; d.textContent='ARCHIVE EDITION';
      const t=document.createElement('div'); t.style.cssText='font-weight:600;margin:4px 0 8px'; t.textContent=item.title;
      const a=document.createElement('a'); a.href=item.file; a.textContent='Read Archived Dispatch →'; a.className='mono';
      c.appendChild(d); c.appendChild(t); c.appendChild(a); grid.appendChild(c);
    }});
  }}
  q.addEventListener('input',()=>{{const s=q.value.toLowerCase(); render(newsData.filter(x=>x.title.toLowerCase().includes(s)));}});
  render(newsData);
}})();
</script>
</body></html>"""


def _render_adam_daily(
    summary: dict[str, Any],
    macro: dict[str, Any],
    equities: dict[str, Any],
    stress_matrix: dict[str, Any],
    events_intel: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    ms = macro.get("series", {})
    quotes = equities.get("quotes", {})
    movers = sorted(
        [
            {"ticker": r["ticker"], "entity_name": r["entity_name"], "price": r["price"], "change_1d_pct": r.get("change_1d_pct") or 0.0,
             "drawdown_1y_pct": (quotes.get(r["ticker"], {}).get("max_drawdown_1y_pct") or 0.0),
             "shadow_rating": r["shadow_rating"], "upside_pct": r["upside_pct"]}
            for r in summary["issuers"]
        ],
        key=lambda x: x["change_1d_pct"],
        reverse=True,
    )
    gainers, decliners = movers[:6], list(reversed(movers[-6:]))
    hitl_top = [r for r in summary["issuers"] if r.get("hitl_divergence_flag")][:10]
    rec_sc = next((s for s in stress_matrix.get("scenarios", []) if s["scenario_id"] == "RECESSION_SHOCK"), {})

    daily_json = {
        "schema_version": "1.0.0",
        "as_of": summary["as_of"],
        "issuer_count": summary["issuer_count"],
        "macro_tape": {k: {"value": v.get("value"), "change_1y": v.get("change_1y"), "date": v.get("observation_date")} for k, v in ms.items()},
        "top_gainers": gainers,
        "top_decliners": decliners,
        "recession_fallen_angels": rec_sc.get("fallen_angels", []),
        "hitl_divergence_count": summary.get("hitl_divergence_count", 0),
    }

    def mv_rows(items: list[dict[str, Any]]) -> str:
        return "".join(
            f"<tr><td><a href='/adam/coverage/reports/{tpl.esc(x['ticker'])}_report.html'><strong>{tpl.esc(x['ticker'])}</strong></a> · {tpl.esc(x['entity_name'][:24])}</td>"
            f"<td class='num'>{tpl.fmt_num(x['price'],'$')}</td><td class='num'>{x['change_1d_pct']:+.2f}%</td>"
            f"<td class='num'>{x['drawdown_1y_pct']:.1f}%</td><td><span class='badge b-obs'>{tpl.esc(x['shadow_rating'])}</span></td></tr>"
            for x in items
        )

    hitl_rows = "".join(
        f"<tr><td><a href='/adam/coverage/reports/{tpl.esc(r['ticker'])}_report.html'><strong>{tpl.esc(r['ticker'])}</strong></a> · {tpl.esc(r['entity_name'][:24])}</td>"
        f"<td><span class='{tpl.badge_cls(r['credit_bucket'])}'>{tpl.esc(r['shadow_rating'])}</span> vs S&amp;P {tpl.esc(r.get('agency_sp'))}</td>"
        f"<td class='num'>{tpl.fmt_num(r['target_price'],'$')} vs Street {tpl.fmt_num(r.get('street_target_mean'),'$')}</td>"
        f"<td><span class='{tpl.badge_cls(r['arbitration_signal'])}'>{tpl.esc(r['arbitration_signal'])}</span></td></tr>"
        for r in hitl_top
    )

    html_doc = f"""<!DOCTYPE html><html lang="en" data-theme="dark"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADAM Daily — Automated Institutional Morning Briefing ({tpl.esc(summary['as_of'][:10])})</title>
<link rel="stylesheet" href="../../shared/ui/adam_tokens.css">
<link rel="stylesheet" href="../../shared/ui/adam_print.css" media="print">
<script src="../../shared/ui/adam_shell.js" defer></script>
<script src="../../shared/ui/adam_handoff.js" defer></script>
<style>{tpl.BASE_CSS}</style></head><body>
<div id="adam-shell-mount"></div>
<main id="main-content" class="wrap">
  <div class="brand">ADAM DAILY // AUTOMATED INSTITUTIONAL MORNING BRIEFING (v30.2)</div>
  <h1>ADAM Daily Market &amp; Credit Briefing — {tpl.esc(summary['as_of'][:10])}</h1>
  <p class="sub">Auto-generated every weekday by GitHub Actions from live FRED rates, SEC EDGAR 8-K filings, and 60-issuer PDIL models · Zero manual copy-paste · <a href="/adam/api/daily_briefing.json">daily_briefing.json</a></p>
  <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px">
    <a class="btn" href="../coverage/index.html">60-Issuer Coverage Hub</a>
    <a class="btn" href="/adam/market-mayhem/">Market Mayhem Desk</a>
    <a class="btn" href="/adam/fortress-hunt/">Fortress &amp; Hunt</a>
    <a class="btn" href="/adam/publications.html">Publications Newsroom</a>
    <a class="btn" href="/adam/showcase/adam_daily_hub_index.html">Historical ADAM Daily Archive (v30)</a>
    <button class="btn" type="button" onclick="window.AdamHandoff&&window.AdamHandoff.open()">Handoff Morning Note ↗</button>
  </div>
  <div class="grid">
    <div class="kpi"><div class="lbl">US 10Y / SOFR</div><div class="val" style="font-size:16px">{tpl.fmt_num(ms.get('DGS10',{}).get('value'),suffix='%')} / {tpl.fmt_num(ms.get('SOFR',{}).get('value'),suffix='%')}</div></div>
    <div class="kpi"><div class="lbl">HY / CCC OAS</div><div class="val" style="font-size:16px">{tpl.fmt_num((ms.get('BAMLH0A0HYM2',{}).get('value') or 0)*100,digits=0)} / {tpl.fmt_num((ms.get('BAMLH0A3HYC',{}).get('value') or 0)*100,digits=0)}bp</div></div>
    <div class="kpi"><div class="lbl">VIX Spot</div><div class="val">{tpl.fmt_num(ms.get('VIXCLS',{}).get('value'))}</div></div>
    <div class="kpi"><div class="lbl">Recession Fallen Angels</div><div class="val" style="font-size:15px">{tpl.esc(', '.join(rec_sc.get('fallen_angels', [])) or 'None')}</div></div>
    <div class="kpi"><div class="lbl">HITL Divergences</div><div class="val">{summary.get('hitl_divergence_count', 0)} / {summary['issuer_count']}</div></div>
  </div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:14px">
    <div class="card"><h2>Top Daily Gainers (60-Issuer Universe)</h2><table><thead><tr><th>Issuer</th><th class="num">Price</th><th class="num">1D Δ</th><th class="num">1Y Max DD</th><th>Rating</th></tr></thead><tbody>{mv_rows(gainers)}</tbody></table></div>
    <div class="card"><h2>Top Daily Decliners (60-Issuer Universe)</h2><table><thead><tr><th>Issuer</th><th class="num">Price</th><th class="num">1D Δ</th><th class="num">1Y Max DD</th><th>Rating</th></tr></thead><tbody>{mv_rows(decliners)}</tbody></table></div>
  </div>
  <div class="card" style="overflow-x:auto">
    <h2>Priority HITL Review Queue (ADAM vs. S&amp;P / Street Consensus)</h2>
    <p class="sub">Issuers where deterministic quantitative credit/valuation models diverge meaningfully from agency ratings or Wall Street consensus targets.</p>
    <table><thead><tr><th>Issuer</th><th>Rating Arbitration</th><th class="num">ADAM vs. Street Target</th><th>Signal</th></tr></thead><tbody>{hitl_rows}</tbody></table>
  </div>
</main></body></html>"""
    return html_doc, daily_json


def main() -> int:
    summary = json.loads((MODELS_DIR / "universe_summary.json").read_text(encoding="utf-8"))
    macro = json.loads((SNAPSHOTS_DIR / "macro_latest.json").read_text(encoding="utf-8"))
    equities = json.loads((SNAPSHOTS_DIR / "equity_latest.json").read_text(encoding="utf-8"))
    stress_matrix = json.loads((MODELS_DIR / "stress_matrix.json").read_text(encoding="utf-8"))
    dislocations = json.loads((MODELS_DIR / "dislocations.json").read_text(encoding="utf-8"))
    events_intel = json.loads((INTEL_DIR / "events_and_news_latest.json").read_text(encoding="utf-8"))
    cls_path = REPO_ROOT / "data" / "surface_classification.json"
    classification = json.loads(cls_path.read_text(encoding="utf-8")) if cls_path.is_file() else {}

    # Preserve existing Market Mayhem PROV-O JSON-LD, Errata audit callout, and verified dispatch list
    mm_path = PUBLIC_DIR / "market-mayhem" / "index.html"
    mm_old = mm_path.read_text(encoding="utf-8") if mm_path.is_file() else ""
    prov_m = re.search(r"<!-- ADAM:MM-PROV-JSONLD:START -->.*?<!-- ADAM:MM-PROV-JSONLD:END -->", mm_old, re.S)
    err_m = re.search(r"<!-- ADAM:MM-ERRATA:START -->.*?<!-- ADAM:MM-ERRATA:END -->", mm_old, re.S)
    nd_m = re.search(r"const newsData\s*=\s*(\[.*?\]);", mm_old, re.S)
    prov_blk = prov_m.group(0) if prov_m else ""
    err_blk = err_m.group(0) if err_m else ""
    nd_json = nd_m.group(1) if nd_m else "[]"

    # 1. Fortress & Hunt
    (PUBLIC_DIR / "fortress-hunt").mkdir(parents=True, exist_ok=True)
    (PUBLIC_DIR / "fortress-hunt" / "index.html").write_text(_render_fortress_hunt(summary, macro, stress_matrix), encoding="utf-8")

    # 2. Market Mayhem
    (PUBLIC_DIR / "market-mayhem").mkdir(parents=True, exist_ok=True)
    (PUBLIC_DIR / "market-mayhem" / "index.html").write_text(
        _render_market_mayhem(summary, macro, dislocations, events_intel, nd_json, prov_blk, err_blk), encoding="utf-8"
    )

    # 3. ADAM Daily
    (PUBLIC_DIR / "daily").mkdir(parents=True, exist_ok=True)
    daily_html, daily_json = _render_adam_daily(summary, macro, equities, stress_matrix, events_intel)
    (PUBLIC_DIR / "daily" / "index.html").write_text(daily_html, encoding="utf-8")
    (REPO_ROOT / "data" / "daily_briefing.json").write_text(json.dumps(daily_json, indent=2) + "\n", encoding="utf-8")

    # 4. Field Guide, User Guide, Walkthrough & FAQ
    (PUBLIC_DIR / "guide").mkdir(parents=True, exist_ok=True)
    guide_html, guide_md = guide_mod.render_field_guide(summary, classification, stress_matrix)
    (PUBLIC_DIR / "guide" / "index.html").write_text(guide_html, encoding="utf-8")
    (DOCS_DIR / "FIELD_GUIDE.md").write_text(guide_md, encoding="utf-8")

    print("Stage 3B Flagship Desks Complete: Fortress & Hunt, Market Mayhem, ADAM Daily, Field Guide & FAQ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
