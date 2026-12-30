# ADAM OS v30.3 Institutional Coverage, Methodology & Benchmark Upgrade Log

> **Locked Baseline:** Tag `v30.2.0` (`release/v30.2`, commit `8337bb0`)
> **Working Branch:** `feat/v30.3-institutional-coverage`
> **Zero-CDN / Zero-Toolchain Discipline:** HTML5, CSS3, ES6 modules, inline SVG, Python 3 stdlib/YAML/Pydantic — presentation strictly decoupled from `core/`, `services/`, and `server/`.

---

## Phase 0: Baseline Lock & Repo Artifact Audit

### Locked `v30.2.0` Rollback Baseline
- **Branch:** `release/v30.2`
- **Immutable Tag:** `v30.2.0` (verified by `.github/workflows/release-pack.yml`: `build_instructions.py --verify`, ruff lint, architecture/hotload/Pages unit suites, deterministic SHA-256 Pages parity)
- **Baseline Coverage:** 60 SEC-verified issuers across 8 custom sectors (`IG=34`, `BB=8`, `B=7`, `CCC=11`), 11 FRED macro/OAS series, 4 credit models, 5 valuation methods, 1,761 classified HTML surfaces.

### Highest-Signal Existing Repo Artifacts Audited & Promoted into Canonical Pipeline
| Repo Artifact | Status | Action in `v30.3` |
|---|---|---|
| `evals/model_registry.yaml` | **Promoted & Expanded** | Parsed live into `data/benchmarks_summary.json` with Quality-vs-Cost AND Quality-vs-Latency Pareto frontiers, domain filters, and unit-economics routing tables. |
| `evals/fixtures/adam_v1_smoke.jsonl` & `evals/registry.json` | **Promoted** | Integrated into AdamBench task-domain breakdown (`credit_underwriting`, `rating_notching`, `macro_synthesis`, `code_harness_verification`). |
| `prompt_library/top50_adam_prompts.yaml` | **Promoted** | Integrated directly into the LLM Explainers, Interaction Guides & Institutional Best Practices section on `benchmarks.html` and `public/guide/index.html`. |
| `showcase/assets/afos-design.css` & `shared/ui/adam_tokens.css` | **Unified** | Aligned all 6 AFOS skins (`obsidian`, `swiss-luxury`, `broadsheet`, `war-room`, `blueprint`, `monochrome`) uniformly across header chrome, content canvas, tables, KPI cards, inline SVGs, and Handoff/Inspector drawers. |
| `scripts/pipeline/{credit_models,valuation_models,run_models}.py` | **Upgraded** | Expanded to 100+ issuers across all 11 official GICS sectors, adding explicit **Cyclicality** (PIT vs. TTC), **Secular Trend**, **Financial Policy / Sponsor**, **LMT Subordination**, and **Peer Comparable** rating-bridge modifiers plus **Supply Chain / AI CapEx Shock** stress testing. |
| `public/daily/`, `public/market-mayhem/`, `public/fortress-hunt/` | **Formalized** | Wired into strict Three-Cadence Publication Architecture (`DAILY` / `WEEKLY` / `QUARTERLY`) with badges, cadence filters, and cross-links. |
| Legacy `showcase/` `v15`–`v30` artifacts | **Preserved & Annotated** | Retained in `directory/archive.html` with automatic Provenance Banner from `api/surface_classification.json` (zero broken backlinks). |

---

## Phase-by-Phase Checkpoint Plan
1. **Phase 0:** Lock `v30.2.0`, audit repo artifacts, initialize upgrade log.
2. **Phase 1:** Expand to 100+ live SEC-verified issuers across all 11 GICS sectors + Cyclical/Secular/Policy/LMT Rating Bridge + Data Center & AI Infrastructure Monitor + 11-GICS Sector Analytics + Portfolio Strengths/Weaknesses & Tail-Risk Roll-Up.
3. **Phase 2:** Formalize Three-Cadence Publishing (`ADAM Daily` = Daily, `Market Mayhem` = Weekly, `Fortress & Hunt` = Quarterly Recaps & 1Y/5Y Bayesian Outlooks).
4. **Phase 3:** Default Header-to-Content 6-Skin Alignment across `afos-design.css`, `adam_tokens.css`, `adam_shell.js`, `afos-shell.js`, and Stage 3 templates + deep cross-linking & enhanced `⌘K`.
5. **Phase 4:** Upgrade `showcase/benchmarks.html` (AdamBench Quality-vs-Cost & Latency Pareto SVGs, domain filter, unit-economics routing matrix, and LLM Operator Playbooks).
6. **Phase 5:** Schema validation, zero-CDN/link audit, full pytest (incl. `test_standalone_distribution.py`), PR, CI, merge, and live Pages verification.
