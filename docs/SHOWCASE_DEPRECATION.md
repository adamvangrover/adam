# Showcase HTML Deprecation & Consolidation Audit

Generated deterministically by `scripts/audit_showcase_html.py`. Only `KEEP_FLAGSHIP`, `KEEP_TERMINAL`, compiled `publications/`, `assets/`, and `data/` are deployed to `_site/`.

## Classification Summary

| Bucket | Count | Deployment Action |
| :--- | ---: | :--- |
| `KEEP_FLAGSHIP` | **10** | Deployed as the 10 canonical AFOS institutional surfaces |
| `KEEP_TERMINAL` | **8** | Retained interactive terminals linked from `console.html` & `site_map.json` |
| `CONVERT_TO_DATA` | **425** | Structured metadata/content extracted into `data/publications/` |
| `BURN_LEGACY` | **359** | Excluded from live `_site/` deployment (preserved read-only in git) |

**Total top-level `showcase/*.html` scanned:** 802

## Retained Interactive Terminals (`KEEP_TERMINAL`)

| File | Title | Category | Maturity |
| :--- | :--- | :--- | :--- |
| `13f_tracker.html` | Institutional 13F Conviction Tracker | Positioning | `BETA` |
| `analyst_os_vCredit.html` | Credit Analyst OS Terminal | Credit Risk | `CORE` |
| `command_center_v30_1.html` | ADAM v30.1 Sovereign Command Center | Operator Console | `CORE` |
| `credit_architect.html` | Credit Risk Architect Workbench | Credit Risk | `CORE` |
| `market_mayhem_dashboard.html` | Market Mayhem Live Telemetry | Publications & Signals | `BETA` |
| `mission_control.html` | Neural Swarm Mission Control | Swarm Telemetry | `BETA` |
| `sentinel_dashboard.html` | 2LoD Sentinel Surveillance Console | Governance & 2LoD | `CORE` |
| `sovereign_dashboard.html` | Sovereign Risk & Macro Dashboard | Macro & World Model | `CORE` |

## Canonical Institutional Surfaces (`KEEP_FLAGSHIP`)

- `showcase/index.html` — //A: AFOS — ADAM Financial Operating System Overview
- `showcase/architecture.html` — Architecture &amp; Core Kernels // AFOS
- `showcase/domains.html` — Domain Expertise &amp; World Modeling // AFOS
- `showcase/benchmarks.html` — Model Benchmarking &amp; Routing // AFOS
- `showcase/pipeline.html` — Scan-to-Publish Intelligence Factory // AFOS
- `showcase/governance.html` — Verification, Lifecycle &amp; 2LoD Assurance // AFOS
- `showcase/workflows.html` — Workflows, Harness &amp; Top 50 Prompt Library // AFOS
- `showcase/publications.html` — Publications Newsroom // AFOS
- `showcase/console.html` — Daily Operator Command Console // AFOS
- `showcase/quickstart.html` — Operator Quickstart &amp; OSS Contribution // AFOS

## Migrated / Converted Editorial Candidates (`CONVERT_TO_DATA` — showing first 30 of 425)

- `1987-10-23_Market_Mayhem.html` — ADAM v23.5 :: Market Mayhem Newsletter - October 23, 1987
- `1Q26_Equity_Research_Desk.html` — ADAM v23.5 :: 1Q26 Equity Research Desk: Optimal Portfolio Architecture and Strategic Archetype Frameworks
- `2008-09-19_Market_Mayhem.html` — ADAM v23.5 :: Market Mayhem Newsletter - September 19, 2008
- `2020-03-20_Market_Mayhem.html` — ADAM v23.5 :: Market Mayhem Newsletter - March 20, 2020
- `2022_Year_in_Review_-_Navigating_a_Turbulent_Market.html` — ADAM v23.5 :: 2022 Year in Review: Navigating a Turbulent Market
- `2023_Year_in_Review_-_A_Year_of_Recovery_and_Resilience.html` — ADAM v23.5 :: 2023 Year in Review: A Year of Recovery and Resilience
- `2024_Year_in_Review_-_Navigating_Uncertainty_and_Transition.html` — ADAM v23.5 :: 2024 Year in Review: Navigating Uncertainty and Transition
- `Alphabet_Inc_Credit_Risk_Rating_Report_20250309.html` — ADAM v23.5 :: Untitled Report
- `Counterfactual_COUNTERFACTUAL_AL_GORE_WINS_2000.html` — ADAM v23.5 :: COUNTERFACTUAL: AL GORE WINS 2000
- `Counterfactual_COUNTERFACTUAL_BITCOIN_BANNED_2013.html` — ADAM v23.5 :: COUNTERFACTUAL: BITCOIN BANNED 2013
- `Counterfactual_COUNTERFACTUAL_THE_2000_SOFT_LANDING.html` — ADAM v23.5 :: COUNTERFACTUAL: THE 2000 SOFT LANDING
- `Counterfactual_COUNTERFACTUAL_THE_2008_LEHMAN_BAILOUT.html` — ADAM v23.5 :: COUNTERFACTUAL: THE 2008 LEHMAN BAILOUT
- `Counterfactual_COUNTERFACTUAL_THE_2024_AI_WINTER.html` — ADAM v23.5 :: COUNTERFACTUAL: THE 2024 AI WINTER
- `Daily_Briefing_2025_01_08.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_01_13.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_01_14.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_01_21.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_01_27.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_01_28.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_01_30.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_02_06.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_02_13.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_02_14.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_02_17.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_02_27.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_02_28.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_03_03.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_03_11.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_03_12.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update
- `Daily_Briefing_2025_03_18.html` — ADAM v23.5 :: Daily Briefing: Tech Correction Update

## Burned Legacy Sprawl (`BURN_LEGACY` — 359 files excluded from `_site/`)

Full machine-readable inventory: `docs/showcase_deprecation_manifest.json`.
