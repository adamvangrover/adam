# ADAM OS v30.3 — Institutional Field Guide, Rating Methodology & FAQ

> **Snapshot:** `2026-12-30` | **Coverage:** `122` Issuers across 11 GICS Sectors (`IG=82`, `BB=16`, `B=10`, `CCC=14`) | **Audited Surfaces:** `1888`

## Live Flagship Pillars & Three-Cadence Publishing
- **Launchpad:** `/adam/index.html`
- **122-Issuer Coverage Hub:** `/adam/coverage/index.html`
- **11-GICS Sector Analytics:** `/adam/sectors/`
- **Tech & Data Center / AI Infrastructure Monitor:** `/adam/datacenter/`
- **Portfolio Strengths, Weaknesses & Tail-Risk Dashboard:** `/adam/portfolio/`
- **ADAM Daily (Daily Cadence):** `/adam/daily/`
- **Market Mayhem (Weekly Cadence):** `/adam/market-mayhem/`
- **Fortress & Hunt (Quarterly Cadence & Waterfall):** `/adam/fortress-hunt/`
- **AdamBench Pareto & LLM Playbooks:** `/adam/benchmarks.html`
- **AFOS Universal Workstation (Offline PWA + Air-Gap):** `/adam/workstation/`
- **Machine APIs:** `/adam/api/ratings_targets.json`, `/adam/api/sector_analytics.json`, `/adam/api/datacenter_monitor.json`, `/adam/api/portfolio_analytics.json`, `/adam/api/stress_matrix.json`, `/adam/api/dislocations.json`, `/adam/api/daily_briefing.json`, `/adam/adam.manifest.json`

## Institutional FAQ
### [Architecture] How does ADAM prevent LLM hallucinations in ratings and target prices?
ADAM enforces strict neuro-symbolic separation (Path A). Every financial ratio, WACC, DCF valuation, Merton Distance-to-Default, Altman Z'', covenant gate, and stress scenario is computed deterministically in Python/JSONLogic/JavaScript from live observed inputs (SEC EDGAR XBRL, FRED, Yahoo Finance). Every figure carries an epistemic tag ([OBSERVED], [OBSERVED_CONSENSUS], [OBSERVED_AGENCY], [CALCULATED], [MODEL_EST]) and a SHA-256 hash.

### [Data & Coverage] Where does the live data come from and how often does it refresh?
Stage 1 & Stage 1B fetch live zero-key feeds every weekday evening via GitHub Actions (.github/workflows/pipeline-refresh.yml): 11 FRED macro/credit OAS series (SOFR–30Y + IG/BB/B/CCC OAS), SEC EDGAR XBRL CompanyFacts & 180-day 8-K material filings, 1-year daily equity closes for 252-day realized volatility & beta, Wall Street consensus price targets, and live news sentiment across all 60 IG–CCC issuers.

### [Credit Models] Why does ADAM run 4 credit models instead of one score?
Single-factor credit scores miss structural or market-implied turning points. ADAM arbitrates Model A (S&P 6x6 BRP x FRP fundamental matrix), Model B (Altman Z''-Score distress detector), Model C (iterative Merton/KMV structural Distance-to-Default & heavy-tailed 1Y EDF), and Model D (observed S&P/Moody's ratings + live FRED IG/BB/B/CCC OAS). When models diverge sharply from agencies or Street targets, HITL_DIVERGENCE_FLAG routes the issuer for human-in-the-loop review.

### [Valuation] How are qualitative overlays governed so they stay defensible?
Qualitative moat, financial policy, and catalyst overlays live in config/qualitative_overlays.yaml and are strictly bounded by Path-A governance: credit adjustments are capped at +/-2 notches and valuation adjustments at +/-15%. Every issuer report prints the exact Rating Audit Bridge and Target Price Bridge so reviewers can inspect quant anchor vs. qualitative delta line by line.

### [Sandboxes] How do the interactive browser sliders and Fortress & Hunt waterfall work offline?
All sensitivity sliders (WACC +/-150 bps, Near-Term Growth +/-300 bps, Exit Multiple +/-2.5x, Qualitative Notches +/-2) and Fortress & Hunt priority waterfalls run 100% client-side in vanilla JavaScript with zero external CDNs or backend calls. You can save the page or use the Air-Gap Workstation build completely offline.

### [Handoffs] How do I hand off an offline sandbox scenario to ChatGPT, Claude, Gemini, Ollama, or MCP?
Click 'Handoff ->' in the top navigation bar or inside any issuer's Interactive Sensitivity Sandbox. Lane 1 copies a grounded prompt pack with your exact live slider values and model SHA-256 for manual copy-paste into any chat model. Lane 2 dispatches directly to an optional BYOK OpenAI-compatible, Anthropic, Gemini, or local Ollama endpoint (keys stay strictly in sessionStorage, never persisted). Lane 3 emits CLI/MCP/curl snippets; Lane 4 downloads a signed W3C PROV-O JSON or Markdown audit packet.

### [Security] Are API keys ever stored in the repository or sent to GitHub Pages?
No. GitHub Pages is 100% static. Any optional API key entered into the Live LLM Gateway tab lives exclusively in your browser's ephemeral sessionStorage (cleared automatically when the tab closes) and goes directly from your browser to your chosen LLM provider. In the Air-Gap Workstation build (CSP connect-src 'none'), outbound gateway calls are blocked at the browser security layer.

### [Versioning] Why do some archived pages show v23, v26, or an older v30 label?
ADAM preserves historical dashboards, counterfactuals, and earlier experimental v30/v31 prototypes rather than deleting institutional memory or breaking old links. Our provenance classifier (scripts/classify_site_surfaces.py) audits every HTML surface by content era and automatically displays a Provenance Banner on historical or experimental pages linking straight to their live v30.2 canonical successor.

### [AI Agents] How can an off-the-shelf AI model hot-load ADAM in one fetch?
Point any URL-capable chat model at https://adamvangrover.github.io/adam/llms.txt (compact routing index) or /adam/adam.manifest.json (unified capability registry). For programmatic/MCP agents, read /adam/api/ratings_targets.json, /adam/api/stress_matrix.json, /adam/api/dislocations.json, and /adam/api/daily_briefing.json, or run `uvx --from git+https://github.com/adamvangrover/adam adam-pack inspect`.

### [Workstation] What is the difference between the Coverage Hub and the AFOS Universal Workstation?
The Coverage Hub (/adam/coverage/) publishes pre-computed, SHA-256 attested research reports, 8-slide IC decks, and interactive stress views for all 60 issuers. The AFOS Universal Workstation (/adam/workstation/) is a downloadable single-file offline PWA (with a zero-egress Air-Gap build) featuring Credit/LMT, Portfolio VaR, client-side .xlsx/.pptx/.docx/.pdf publishing, and SLM Foundry studios preloaded with the live 60-issuer shard.

### [Extending] How do I add a new ticker or custom stress scenario to the pipeline?
Add the issuer's ticker, verified 10-digit SEC CIK, sector, and CICRA score to config/coverage_universe.yaml, add its agency benchmark to config/agency_ratings.yaml (and optional bounded overlay to config/qualitative_overlays.yaml), then run Stages 1 -> 1B -> 2 -> 3 locally or trigger the GitHub Actions workflow with the ticker subset.

### [Disclaimers] Is ADAM OS investment advice?
No. ADAM OS is open-source financial operating software and deterministic research infrastructure for educational, analytical, and institutional workflow engineering purposes. All model outputs, shadow ratings, and target prices are programmatic estimates and not investment advice.
