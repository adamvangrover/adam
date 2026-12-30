"""Renderer for the Unified ADAM Field Guide, User Guide, Tutorials, Repo Evolution Timeline & Institutional FAQ.

Outputs both public/guide/index.html (live interactive web manual) and docs/FIELD_GUIDE.md.
"""
from __future__ import annotations

from typing import Any

import templates_html as tpl

FAQ_ITEMS: list[tuple[str, str, str]] = [
    ("Architecture", "How does ADAM prevent LLM hallucinations in ratings and target prices?",
     "ADAM enforces strict neuro-symbolic separation (Path A). Every financial ratio, WACC, DCF valuation, Merton Distance-to-Default, Altman Z'', covenant gate, and stress scenario is computed deterministically in Python/JSONLogic/JavaScript from live observed inputs (SEC EDGAR XBRL, FRED, Yahoo Finance). Every figure carries an epistemic tag ([OBSERVED], [OBSERVED_CONSENSUS], [OBSERVED_AGENCY], [CALCULATED], [MODEL_EST]) and a SHA-256 hash."),
    ("Data & Coverage", "Where does the live data come from and how often does it refresh?",
     "Stage 1 & Stage 1B fetch live zero-key feeds every weekday evening via GitHub Actions (.github/workflows/pipeline-refresh.yml): 11 FRED macro/credit OAS series (SOFR–30Y + IG/BB/B/CCC OAS), SEC EDGAR XBRL CompanyFacts & 180-day 8-K material filings, 1-year daily equity closes for 252-day realized volatility & beta, Wall Street consensus price targets, and live news sentiment across all 60 IG–CCC issuers."),
    ("Credit Models", "Why does ADAM run 4 credit models instead of one score?",
     "Single-factor credit scores miss structural or market-implied turning points. ADAM arbitrates Model A (S&P 6x6 BRP x FRP fundamental matrix), Model B (Altman Z''-Score distress detector), Model C (iterative Merton/KMV structural Distance-to-Default & heavy-tailed 1Y EDF), and Model D (observed S&P/Moody's ratings + live FRED IG/BB/B/CCC OAS). When models diverge sharply from agencies or Street targets, HITL_DIVERGENCE_FLAG routes the issuer for human-in-the-loop review."),
    ("Valuation", "How are qualitative overlays governed so they stay defensible?",
     "Qualitative moat, financial policy, and catalyst overlays live in config/qualitative_overlays.yaml and are strictly bounded by Path-A governance: credit adjustments are capped at +/-2 notches and valuation adjustments at +/-15%. Every issuer report prints the exact Rating Audit Bridge and Target Price Bridge so reviewers can inspect quant anchor vs. qualitative delta line by line."),
    ("Sandboxes", "How do the interactive browser sliders and Fortress & Hunt waterfall work offline?",
     "All sensitivity sliders (WACC +/-150 bps, Near-Term Growth +/-300 bps, Exit Multiple +/-2.5x, Qualitative Notches +/-2) and Fortress & Hunt priority waterfalls run 100% client-side in vanilla JavaScript with zero external CDNs or backend calls. You can save the page or use the Air-Gap Workstation build completely offline."),
    ("Handoffs", "How do I hand off an offline sandbox scenario to ChatGPT, Claude, Gemini, Ollama, or MCP?",
     "Click 'Handoff ->' in the top navigation bar or inside any issuer's Interactive Sensitivity Sandbox. Lane 1 copies a grounded prompt pack with your exact live slider values and model SHA-256 for manual copy-paste into any chat model. Lane 2 dispatches directly to an optional BYOK OpenAI-compatible, Anthropic, Gemini, or local Ollama endpoint (keys stay strictly in sessionStorage, never persisted). Lane 3 emits CLI/MCP/curl snippets; Lane 4 downloads a signed W3C PROV-O JSON or Markdown audit packet."),
    ("Security", "Are API keys ever stored in the repository or sent to GitHub Pages?",
     "No. GitHub Pages is 100% static. Any optional API key entered into the Live LLM Gateway tab lives exclusively in your browser's ephemeral sessionStorage (cleared automatically when the tab closes) and goes directly from your browser to your chosen LLM provider. In the Air-Gap Workstation build (CSP connect-src 'none'), outbound gateway calls are blocked at the browser security layer."),
    ("Versioning", "Why do some archived pages show v23, v26, or an older v30 label?",
     "ADAM preserves historical dashboards, counterfactuals, and earlier experimental v30/v31 prototypes rather than deleting institutional memory or breaking old links. Our provenance classifier (scripts/classify_site_surfaces.py) audits every HTML surface by content era and automatically displays a Provenance Banner on historical or experimental pages linking straight to their live v30.2 canonical successor."),
    ("AI Agents", "How can an off-the-shelf AI model hot-load ADAM in one fetch?",
     "Point any URL-capable chat model at https://adamvangrover.github.io/adam/llms.txt (compact routing index) or /adam/adam.manifest.json (unified capability registry). For programmatic/MCP agents, read /adam/api/ratings_targets.json, /adam/api/stress_matrix.json, /adam/api/dislocations.json, and /adam/api/daily_briefing.json, or run `uvx --from git+https://github.com/adamvangrover/adam adam-pack inspect`."),
    ("Workstation", "What is the difference between the Coverage Hub and the AFOS Universal Workstation?",
     "The Coverage Hub (/adam/coverage/) publishes pre-computed, SHA-256 attested research reports, 8-slide IC decks, and interactive stress views for all 60 issuers. The AFOS Universal Workstation (/adam/workstation/) is a downloadable single-file offline PWA (with a zero-egress Air-Gap build) featuring Credit/LMT, Portfolio VaR, client-side .xlsx/.pptx/.docx/.pdf publishing, and SLM Foundry studios preloaded with the live 60-issuer shard."),
    ("Extending", "How do I add a new ticker or custom stress scenario to the pipeline?",
     "Add the issuer's ticker, verified 10-digit SEC CIK, sector, and CICRA score to config/coverage_universe.yaml, add its agency benchmark to config/agency_ratings.yaml (and optional bounded overlay to config/qualitative_overlays.yaml), then run Stages 1 -> 1B -> 2 -> 3 locally or trigger the GitHub Actions workflow with the ticker subset."),
    ("Disclaimers", "Is ADAM OS investment advice?",
     "No. ADAM OS is open-source financial operating software and deterministic research infrastructure for educational, analytical, and institutional workflow engineering purposes. All model outputs, shadow ratings, and target prices are programmatic estimates and not investment advice."),
]


def render_field_guide(
    summary: dict[str, Any],
    classification: dict[str, Any],
    stress_matrix: dict[str, Any],
) -> tuple[str, str]:
    as_of = summary["as_of"][:10]
    bd = summary.get("bucket_distribution", {})
    tc = classification.get("tier_counts", {})
    faq_html = "".join(
        f"<details class='card faq-item' data-q='{tpl.esc((cat + ' ' + q + ' ' + a).lower())}' style='margin:8px 0;padding:12px 16px'>"
        f"<summary style='cursor:pointer;font-weight:700;display:flex;gap:8px;align-items:center'>"
        f"<span class='badge b-obs'>{tpl.esc(cat)}</span><span>{tpl.esc(q)}</span></summary>"
        f"<p class='sub' style='margin:10px 0 0;color:var(--text)'>{tpl.esc(a)}</p></details>"
        for cat, q, a in FAQ_ITEMS
    )
    era_rows = "".join(
        f"<tr><td class='mono'>{tpl.esc(era)}</td><td class='num'>{cnt}</td></tr>"
        for era, cnt in list(classification.get("era_counts", {}).items())[:10]
    )

    icnt = summary["issuer_count"]
    html_doc = f"""<!DOCTYPE html><html lang="en" data-theme="obsidian"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADAM OS v30.3 — Field Guide, Rating Methodology, Walkthrough &amp; FAQ</title>
<link rel="stylesheet" href="../../shared/ui/adam_tokens.css">
<link rel="stylesheet" href="../../shared/ui/adam_print.css" media="print">
<script src="../../shared/ui/adam_shell.js" defer></script>
<script src="../../shared/ui/adam_handoff.js" defer></script>
<style>{tpl.BASE_CSS}
details summary::-webkit-details-marker{{display:none}}
.pillar-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:12px 0}}
.pillar{{background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:14px}}
.pillar h3{{margin:0 0 6px;font-size:15px;color:var(--accent)}}
</style></head><body>
<div id="adam-shell-mount"></div>
<main id="main-content" class="wrap">
  <div class="brand">ADAM OS v30.3 // FIELD GUIDE · RATING METHODOLOGY · WALKTHROUGH · FAQ</div>
  <h1>Institutional Operator Field Guide &amp; System Handbook</h1>
  <p class="sub">One cohesive manual for human analysts, portfolio managers, developers, and AI agents · Snapshot {tpl.esc(as_of)} · {icnt} Issuers across 11 GICS Sectors · {classification.get('total_html_surfaces', 0):,} Audited Surfaces</p>
  <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px">
    <a class="btn" href="/adam/index.html">Launchpad</a>
    <a class="btn" href="/adam/coverage/index.html">{icnt}-Issuer Coverage Hub</a>
    <a class="btn" href="/adam/sectors/">11-GICS Sectors</a>
    <a class="btn" href="/adam/datacenter/">Data Center Monitor</a>
    <a class="btn" href="/adam/portfolio/">Portfolio Analytics</a>
    <a class="btn" href="/adam/benchmarks.html">AdamBench &amp; LLM Guides</a>
    <button class="btn" type="button" onclick="window.AdamHandoff&&window.AdamHandoff.open()">Open Handoff Engine ↗</button>
  </div>

  <div class="card">
    <h2>1. Platform Map — Coverage, Analytics &amp; Three-Cadence Publishing</h2>
    <p class="sub">Every canonical v30.3 desk shares the same unified top ribbon, 6 aligned header-to-content skins (Obsidian, Swiss Luxury, Broadsheet, War Room, Blueprint, Monochrome), universal <code>⌘K</code> search, and the Offline-to-Live Handoff drawer.</p>
    <div class="pillar-grid">
      <div class="pillar"><h3><a href="/adam/coverage/index.html">1. {icnt}-Issuer Coverage Hub</a></h3><p class="muted">Live reports, peer comparisons, 8-slide IC decks &amp; interactive sliders across all 11 GICS sectors and 6 rating bands (IG={bd.get('IG',0)}, BB={bd.get('BB',0)}, B={bd.get('B',0)}, CCC={bd.get('CCC',0)}).</p></div>
      <div class="pillar"><h3><a href="/adam/sectors/">2. Sectors, Data Centers &amp; Portfolio</a></h3><p class="muted">11-GICS dispersion heatmap (<a href="/adam/sectors/">/sectors/</a>), 41-issuer Tech/AI Infrastructure Monitor (<a href="/adam/datacenter/">/datacenter/</a>), and Portfolio Tail-Risk Dashboard (<a href="/adam/portfolio/">/portfolio/</a>).</p></div>
      <div class="pillar"><h3><a href="/adam/daily/">3. Three-Cadence Editorial Desks</a></h3><p class="muted"><strong>Daily:</strong> <a href="/adam/daily/">ADAM Daily</a> · <strong>Weekly:</strong> <a href="/adam/market-mayhem/">Market Mayhem</a> · <strong>Quarterly:</strong> <a href="/adam/fortress-hunt/">Fortress &amp; Hunt</a> (1Y/5Y Bayesian Outlooks &amp; Waterfall).</p></div>
      <div class="pillar"><h3><a href="/adam/benchmarks.html">4. AdamBench, Pareto &amp; LLM Playbooks</a></h3><p class="muted">Interactive Quality-vs-Cost &amp; Latency Pareto curves, unit-economics routing matrix, neuro-symbolic explainers, and Top-50 prompt library.</p></div>
      <div class="pillar"><h3><a href="/adam/workstation/index.html">5. AFOS Universal Workstation</a></h3><p class="muted">6 standalone offline PWA targets (including zero-egress Air-Gap CSP build) preloaded with the live issuer shard.</p></div>
      <div class="pillar"><h3><a href="/adam/directory/">6. Directory, Catalog &amp; Process</a></h3><p class="muted">Complete surface Directory, Machine Catalog, 5-Stage Process Inspector, and W3C PROV-O API endpoints.</p></div>
    </div>
  </div>

  <div class="card" id="rating-methodology">
    <h2>2. Institutional Credit Rating Methodology &amp; Cyclical/Secular Notching Bridge</h2>
    <p class="sub">Aligned with S&amp;P Corporate Ratings Methodology, Moody's/Fitch peer benchmarking, and GSIB 2LoD model risk standards (SR 11-7). Every issuer prints the full step-by-step bridge:</p>
    <table><thead><tr><th>Bridge Component</th><th>Deterministic Rule &amp; Bounds</th><th>Institutional Rationale</th></tr></thead><tbody>
      <tr><td><strong>Quantitative Anchor</strong></td><td>S&amp;P 6×6 BRP (CICRA + margin/scale) × FRP (Net Leverage, Int. Coverage, FCF/Debt)</td><td>Establishes an auditable through-the-cycle baseline directly from SEC EDGAR XBRL filings.</td></tr>
      <tr><td><strong>Market &amp; Distress Signals</strong></td><td>Merton/KMV Structural DD (<code>±1</code> notch) + Altman Z'' Distress Override (<code>-2/0</code>)</td><td>Captures equity-market volatility, debt barrier distance, and early balance-sheet deterioration.</td></tr>
      <tr><td><strong>Cyclicality Modifier</strong></td><td><code>cyclicality_adj</code> (<code>-1 / 0 / +1</code> via <code>config/sector_taxonomy.yaml</code>)</td><td>Adjusts point-in-time peak/trough metrics in high-cyclical sectors (Autos, Energy, Metals) vs. defensive regulated utilities/staples.</td></tr>
      <tr><td><strong>Secular Trend Modifier</strong></td><td><code>secular_trend_adj</code> (<code>-1 / 0 / +1</code>)</td><td>Reflects structural AI compute/power tailwinds vs. structural headwinds (legacy retail, office CRE, linear wireline).</td></tr>
      <tr><td><strong>Financial Policy &amp; LMT Risk</strong></td><td><code>policy_lmt_adj</code> (<code>-1 / 0 / +1</code>) + bounded Qualitative Overlay (cap <code>±2</code> total)</td><td>Penalizes aggressive LBO/sponsor dividends, priming/LMT subordination risk, or rewards fortress net-cash balance sheets.</td></tr>
      <tr><td><strong>Confidence Band &amp; HITL Gate</strong></td><td><code>HIGH</code> (≤1 notch vs. S&amp;P), <code>MEDIUM</code> (2 notches), <code>REVIEW_HITL</code> (≥3 notches)</td><td>Routes material model-vs-agency or model-vs-Street divergences to mandatory human credit committee review.</td></tr>
    </tbody></table>
  </div>

  <div class="card">
    <h2>3. End-to-End 5-Stage Deterministic Pipeline Walkthrough</h2>
    <table><thead><tr><th>Stage</th><th>Script</th><th>Observed Inputs &amp; Deterministic Outputs</th></tr></thead><tbody>
      <tr><td class="mono">STAGE 1</td><td class="mono">scripts/pipeline/ingest_market_and_filings.py</td><td>Live 11 FRED series (SOFR–30Y, IG/BB/B/CCC OAS, VIX), {icnt} SEC EDGAR XBRL CompanyFacts, 1Y daily equity closes for 252-day realized volatility &amp; beta vs SPY.</td></tr>
      <tr><td class="mono">STAGE 1B</td><td class="mono">scripts/pipeline/ingest_intel.py</td><td>Live Wall Street consensus targets &amp; Buy/Hold/Sell counts, SEC EDGAR 180-day 8-K material events &amp; official SIC codes, and live news sentiment.</td></tr>
      <tr><td class="mono">STAGE 2</td><td class="mono">scripts/pipeline/run_models.py</td><td>Cross-source EDGAR/Yahoo reconciliation, 4 credit models + cyclical/secular rating bridge, 5 valuation methods, 5-scenario stress matrix (incl. <code>SUPPLY_CHAIN_SHOCK</code>), and Sector/Data Center/Portfolio rollups.</td></tr>
      <tr><td class="mono">STAGE 3</td><td class="mono">generate_artifacts.py + generate_flagship_desks.py + generate_analytics_views.py</td><td>{icnt} HTML/MD reports (with peers, business drivers &amp; sliders), {icnt} 8-slide IC decks, Sectors/Data Center/Portfolio hubs, and Daily/Weekly/Quarterly desks.</td></tr>
      <tr><td class="mono">STAGE 4</td><td class="mono">scripts/build_pages_site.py</td><td>Deterministic SHA-256 verified GitHub Pages assembly, AdamBench Pareto data contracts, strict-link QA gate, Playwright E2E, and read-only JSON APIs.</td></tr>
    </tbody></table>
    <p class="sub">Inspect cryptographic run hashes live at <a href="/adam/coverage/process.html">Show the Process (5-Stage Lineage) →</a> or try the interactive labs at <a href="/adam/tutorials/">Tutorials &amp; Walkthroughs →</a>.</p>
  </div>

  <div class="card">
    <h2>4. Offline Sandbox → Live Handoff Playbook</h2>
    <p class="sub">Run zero-latency deterministic stress scenarios offline in any browser, then click <strong>Handoff ↗</strong> in the top bar (or inside any report sandbox) to bridge into live AI workflows:</p>
    <ul>
      <li><strong>Lane 1 — Manual Copy-Paste Prompt Pack:</strong> Generates a Path-A grounded prompt (IC Memo, Red-Team Challenger, 8-K Triage, Board Brief) with your live slider values and <code>model_sha256</code> for ChatGPT, Claude, Gemini, or Perplexity.</li>
      <li><strong>Lane 2 — Optional BYOK Live LLM Gateway:</strong> Connect directly to OpenAI, OpenRouter, Anthropic, Gemini, or <strong>Local Ollama (<code>localhost:11434</code>)</strong>. Keys live strictly in browser <code>sessionStorage</code> and are disabled in Air-Gap CSP builds.</li>
      <li><strong>Lane 3 — Agent / CLI / MCP Snippets:</strong> Ready-to-run <code>curl</code> and <code>uvx adam-pack</code> commands pointing directly at <code>/adam/api/*.json</code> and <code>/adam/adam.manifest.json</code>.</li>
      <li><strong>Lane 4 — Signed W3C PROV-O Audit Packet:</strong> Download <code>.json</code> or <code>.md</code> envelopes for IC records or GitHub Issues.</li>
    </ul>
  </div>

  <div class="card">
    <h2>5. Repo Evolution &amp; Provenance Re-Versioning ({classification.get('total_html_surfaces', 0):,} Audited Surfaces)</h2>
    <p class="sub">ADAM preserves historical pages to protect backlinks and showcase multi-year engineering progress, while accurately classifying legacy eras and early experimental <code>v30</code>/<code>v31</code> runs:</p>
    <div class="grid">
      <div class="kpi"><div class="lbl">Canonical Live Surfaces</div><div class="val">{tc.get('CANONICAL_v30_2', 0)}</div></div>
      <div class="kpi"><div class="lbl">Early Exp. v30/v31 (Annotated)</div><div class="val">{tc.get('EXPERIMENTAL_LAB_HISTORICAL', 0)}</div></div>
      <div class="kpi"><div class="lbl">Historical Archive (v15–v29)</div><div class="val">{tc.get('HISTORICAL_ARCHIVE', 0)}</div></div>
      <div class="kpi"><div class="lbl">Canonical CDN Violations</div><div class="val">{len(classification.get('canonical_external_cdn_violations', []))}</div></div>
    </div>
    <table><thead><tr><th>Re-Classified Era</th><th class="num">HTML Surfaces</th></tr></thead><tbody>{era_rows}</tbody></table>
    <p class="sub">Machine-readable audit: <a href="/adam/api/surface_classification.json">/adam/api/surface_classification.json</a> · Complete browsable index: <a href="/adam/directory/archive.html">Directory Complete Archive →</a></p>
  </div>

  <div class="card">
    <h2>6. Frequently Asked Questions (Searchable Institutional FAQ)</h2>
    <div class="controls"><input id="faq-q" type="search" placeholder="Search FAQ (hallucination, Merton, sliders, Ollama, Air-Gap, v30...)" style="min-width:320px;flex:1" aria-label="Search FAQ"></div>
    <div id="faq-list">{faq_html}</div>
  </div>
</main>
<script>(()=>{{
  const q=document.getElementById('faq-q'), items=[...document.querySelectorAll('.faq-item')];
  if(q) q.addEventListener('input',()=>{{
    const t=q.value.toLowerCase();
    items.forEach(d=>{{ const ok=!t||d.dataset.q.includes(t); d.style.display=ok?'':'none'; if(t&&ok) d.open=true; }});
  }});
}})();</script>
</body></html>"""

    md_doc = "\n".join([
        "# ADAM OS v30.3 — Institutional Field Guide, Rating Methodology & FAQ",
        "",
        f"> **Snapshot:** `{as_of}` | **Coverage:** `{icnt}` Issuers across 11 GICS Sectors (`IG={bd.get('IG',0)}`, `BB={bd.get('BB',0)}`, `B={bd.get('B',0)}`, `CCC={bd.get('CCC',0)}`) | **Audited Surfaces:** `{classification.get('total_html_surfaces', 0)}`",
        "",
        "## Live Flagship Pillars & Three-Cadence Publishing",
        "- **Launchpad:** `/adam/index.html`",
        f"- **{icnt}-Issuer Coverage Hub:** `/adam/coverage/index.html`",
        "- **11-GICS Sector Analytics:** `/adam/sectors/`",
        "- **Tech & Data Center / AI Infrastructure Monitor:** `/adam/datacenter/`",
        "- **Portfolio Strengths, Weaknesses & Tail-Risk Dashboard:** `/adam/portfolio/`",
        "- **ADAM Daily (Daily Cadence):** `/adam/daily/`",
        "- **Market Mayhem (Weekly Cadence):** `/adam/market-mayhem/`",
        "- **Fortress & Hunt (Quarterly Cadence & Waterfall):** `/adam/fortress-hunt/`",
        "- **AdamBench Pareto & LLM Playbooks:** `/adam/benchmarks.html`",
        "- **AFOS Universal Workstation (Offline PWA + Air-Gap):** `/adam/workstation/`",
        "- **Machine APIs:** `/adam/api/ratings_targets.json`, `/adam/api/sector_analytics.json`, `/adam/api/datacenter_monitor.json`, `/adam/api/portfolio_analytics.json`, `/adam/api/stress_matrix.json`, `/adam/api/dislocations.json`, `/adam/api/daily_briefing.json`, `/adam/adam.manifest.json`",
        "",
        "## Institutional FAQ",
        *[f"### [{cat}] {q}\n{a}\n" for cat, q, a in FAQ_ITEMS],
    ])
    return html_doc, md_doc
