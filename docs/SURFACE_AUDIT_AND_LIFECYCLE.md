# ADAM OS Surface Provenance Audit & Lifecycle Re-Versioning (Pre-v30.2)

> **Generated:** `2026-12-30T16:45:39Z` | **Commit:** `30404b7` | **Total Audited HTML Surfaces:** `1888`

## 1. Lifecycle Classification Policy
ADAM preserves historical artifacts rather than deleting institutional memory, while clearly separating live production from experimental prototypes and historical eras:

| Lifecycle Tier | Count | Governance & UX Treatment |
|---|---:|---|
| `CANONICAL_v30_2` | **275** | Live production institutional surfaces: unified navigation spine, zero external CDN dependencies, live FRED/EDGAR/Consensus hydration, and Offline→Live Handoff drawer. |
| `EXPERIMENTAL_LAB_HISTORICAL` | **275** | Early experimental `v30`/`v30.4`/`v31.1` runs mislabeled as current. Preserved for provenance with automatic historical-prototype banner pointing to live `v30.2` successors. |
| `HISTORICAL_ARCHIVE` | **1338** | Evolutionary `v15`–`v29` dashboards, historical Market Mayhem dispatches, counterfactuals, and dated briefings. Preserved in Directory Archive with zero broken links. |

## 2. Re-Versioned Era Distribution
| True Era | Surface Count |
|---|---:|
| `2026-archive` | 471 |
| `v23-archive` | 441 |
| `v30.2-production` | 275 |
| `legacy-archive` | 272 |
| `v30.0-lab-experiment` | 210 |
| `v26-archive` | 92 |
| `v30.x-experimental-prototype` | 65 |
| `v24-archive` | 31 |
| `v25-archive` | 10 |
| `v15-archive` | 9 |
| `v22-archive` | 6 |
| `v19-archive` | 3 |
| `v21-archive` | 2 |
| `2025-archive` | 1 |

## 3. Flagged Early Experimental `v30`/`v31` Prototypes (Top 20)
| Path | Declared Tags | Content Date | Re-Classified Era | Live v30.2 Successor |
|---|---|---|---|---|
| `showcase/adam_convergence_live_neural_link.html` | `n/a` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/adam_daily_hub_index.html` | `v30` | `n/a` | `v30.x-experimental-prototype` | [ADAM Daily Live Morning Briefing (v30.3)](/adam/daily/) |
| `showcase/adam_os_v30.html` | `v30.0` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/antigravity_app.html` | `v30.1` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/apps/file_explorer.html` | `v30.0` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/chronos_time_machine.html` | `v30.0` | `2026-03-12` | `v30.0-lab-experiment` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/command_center_v30_1.html` | `v30.1` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/dashboards/README.html` | `v30.1` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/dashboards/adam_convergence_live_neural_link.html` | `v30` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/dashboards/adam_daily_hub_index.html` | `v30` | `n/a` | `v30.x-experimental-prototype` | [ADAM Daily Live Morning Briefing (v30.3)](/adam/daily/) |
| `showcase/dashboards/adam_v30_1_institutional_financial_os.html` | `v30.1` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/dashboards/adam_v30_3_institutional_financial_os.html` | `v30.3` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/dashboards/adam_v30_4_precision_institutional_terminal.html` | `v30.1, v30.4` | `n/a` | `v30.x-experimental-prototype` | [AFOS Universal Standalone Workstation Suite (v30.3)](/adam/workstation/index.html) |
| `showcase/dashboards/adam_v31_0_cyber_retro_institutional_os.html` | `v31.0` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/dashboards/agent_gallery.html` | `v30` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/dashboards/agent_viewer.html` | `v30` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/dashboards/agents.html` | `v30` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/dashboards/analyst_os.html` | `v30` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/dashboards/api_docs.html` | `v30` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |
| `showcase/dashboards/avg_search.html` | `v30` | `n/a` | `v30.x-experimental-prototype` | [ADAM OS v30.2 Unified Launchpad](/adam/index.html) |

## 4. Case-Collision Inventory (`showcase/`: 20 pairs)
- `showcase/1987-10-23_Market_Mayhem.html` ↔ `showcase/1987-10-23_market_mayhem.html`
- `showcase/2008-09-19_Market_Mayhem.html` ↔ `showcase/2008-09-19_market_mayhem.html`
- `showcase/2020-03-20_Market_Mayhem.html` ↔ `showcase/2020-03-20_market_mayhem.html`
- `showcase/Daily_Briefing_2026_03_02.html` ↔ `showcase/daily_briefing_2026_03_02.html`
- `showcase/Deep_Dive_20251210.html` ↔ `showcase/deep_dive_20251210.html`
- `showcase/Equity_Research_20251210.html` ↔ `showcase/equity_research_20251210.html`
- `showcase/House_View_20251210.html` ↔ `showcase/house_view_20251210.html`
- `showcase/House_View_2026_03_01.html` ↔ `showcase/house_view_2026_03_01.html`
- `showcase/Industry_Report_20251210.html` ↔ `showcase/industry_report_20251210.html`
- `showcase/Market_Mayhem_20251209.html` ↔ `showcase/market_mayhem_20251209.html`
- `showcase/Market_Mayhem_20251210.html` ↔ `showcase/market_mayhem_20251210.html`
- `showcase/Market_Pulse_2026_02_20.html` ↔ `showcase/market_pulse_2026_02_20.html`
- `showcase/MM04042025.html` ↔ `showcase/mm04042025.html`
- `showcase/MM05022025.html` ↔ `showcase/mm05022025.html`
- `showcase/MM08292025.html` ↔ `showcase/mm08292025.html`
- `showcase/MM10312025.html` ↔ `showcase/mm10312025.html`
- `showcase/MM11132025.html` ↔ `showcase/mm11132025.html`
- `showcase/MM12022025.html` ↔ `showcase/mm12022025.html`
- `showcase/Tech_Watch_20251210.html` ↔ `showcase/tech_watch_20251210.html`
- `showcase/Weekly_Recap_20251210.html` ↔ `showcase/weekly_recap_20251210.html`

## 5. Canonical Zero-CDN Hygiene
- Canonical surfaces with external CDN links: **0**
