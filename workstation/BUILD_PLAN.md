# AFOS Universal Standalone Workstation Suite — Build Plan (Phase 0)

> Generated after Phase 0 repository discovery & local toolchain audit on `adamvangrover/adam`.
> Principle: **Strictly Additive & Leverage-First** — zero modifications to Path A core files or lockfiles (`uv.lock`, `rust/Cargo.lock`, `pnpm-lock.yaml`). All new source lives under `workstation/`; compiled multi-target bundles emit to `_site/workstation/`.

---

## 1. Repository Asset Inventory

| Asset Category | Discovered Repo Sources | Consumer Studio / Shard |
| :--- | :--- | :--- |
| **Corporate Credit & Financials** | `data/company_data_expanded.json` (10 issuers), `data/sp500_ai_overviews.jsonl` (50 S&P 500 issuers), `data/credit_rating_decision_tree_v3.json`, `data/risk_rating_mapping.json` | `shard_corporates_credit.json.gz` → Studio A |
| **PDIL Deterministic Rules** | `reports/market_mayhem/2026-11-25/pdil_v30_next.json` (`pdil_v30.next.2026-11-25`) | `shard_corporates_credit.json.gz` → Tier 0 JSONLogic Engine |
| **Macro, Curves & Portfolio** | `data/market_snapshot.json`, `data/example_user_portfolio.json`, `data/fortress_hunt_model.json`, `reports/fortress_hunt/top50_master_data.json` (50 ranked barbell/hedge positions) | `shard_macro_portfolio.json.gz` → Studio B |
| **Publishing & Briefing Archive** | `data/market_mayhem_archive.json` (40 archival issues), Fortress & Hunt outlook schemas, Credit Memo & Slide Deck templates | `shard_publishing_templates.json.gz` → Studio C |
| **SLM Prompts, Evals & Model Registry** | `prompt_library/prompt_manifest.json` (23 prompts), `prompt_library/core_system.md`, `evals/fixtures/adam_v1_smoke.jsonl` (6 Layer 0/1 fixtures), `evals/model_registry.yaml`, `config/llm_routing.yaml` | `shard_slm_evals.json.gz` → Studio D & RouterEngine |
| **Rust & Python Kernels** | `rust/adam_core/src/{pdil_gate,risk,stress,statistics,portfolio}.rs`, `core_kernel/` | Tier 1B `afos-bridge` & Tauri Native FFI Bridge |
| **Existing UI Surfaces** | `apps/studio/` (6-Dimension Review Console), `showcase/` | Reference visual alignment (untouched) |

---

## 2. Local Toolchain Capability Audit

| Tool | Detected Version / Status | Usage in This Session |
| :--- | :--- | :--- |
| **Node.js** | `v22.23.5` (native ESM, `node:zlib`, `node:crypto`, `node:test`) | Zero-dependency shard compiler, multi-target HTML bundler, and golden regression runner |
| **Python 3** | `3.12.16` (stdlib `http.server`, `json`, `gzip`, `hashlib`) | Runnable localhost `afos-bridge` daemon (`127.0.0.1:8787`) |
| **uv / pnpm** | `uv 0.13.9`, `pnpm` available | Lockfiles verified in sync; preserved untouched |
| **Rust / Cargo** | `cargo 1.100.0` / `rustc` | Syntax & Cargo layout alignment for Tauri v2 scaffold (no offline crates.io pull required) |
| **Playwright / Chromium** | `/usr/bin/google-chrome`, `/opt/pyenv/shims/playwright` | Headless offline verification across all compiled HTML targets |
| **WASM / Tauri CLI** | `wasm-pack` / `tauri-cli` not pre-installed | Native Tauri v2 shell scaffolded cleanly for local `cargo tauri build` |

---

## 3. Deliverable Classification

### BUILD_NOW (Implemented, Tested, and Compiled in This Session)
1. **Modular Source Architecture (`workstation/src/`)**:
   - `core/state_bus.js` — Canonical `AFOS_STATE` bus, 1-click cross-studio flows, Air-Gap/MNPI Kill Switch, W3C PROV-O JSON-LD SHA-256 attestation, OPFS/IndexedDB shard + delta-patch store.
   - `core/jsonlogic.js` — Auditable zero-`eval` JSONLogic evaluator running `pdil_v30.next.2026-11-25`.
   - `core/credit_engine.js` — Deterministic scorecard, Merton PD, S&P/Moody's/SNC rating, DCF + EV/EBITDA comps target price, LMT/APR waterfall, `as_of_ts` staleness engine (`FRESH` / `STALE_T1` / `STALE_T2`).
   - `core/portfolio_engine.js` — Mean-variance, risk-parity, and 75/25 barbell optimizers, cash-flow/budget planner, seeded Monte Carlo VaR/CVaR (with Web Worker execution), issuer/sector/rating limit-breach engine.
   - `core/publishing_engine.js` — Pure client-side offline generators for `.xlsx` (OOXML with real Excel formulas), `.pptx` (OOXML slide deck), `.docx` (OOXML report), `.pdf` (PDF 1.4 + print-CSS), Markdown, and W3C PROV-O JSON-LD.
   - `core/slm_engine.js` — JSONL eval editor & Layer 0 × Layer 1 scorer, reasoning-trace & `h_ver` verifier inspector, WebGPU/WASM adapter hook (WebLLM / Transformers.js compatible), micro-LoRA estimator, and runnable training/post-training recipe exporter (MLX, PyTorch SFT/QLoRA, DPO/GRPO, `uv`, `llama.cpp`).
   - `core/router_engine.js` — 5-Tier adaptive routing ladder (Tier 0 → Tier 1A → Tier 1B → Tier 2 → Tier 3 Sovereign/VPC → Tier 4 Hosted), SR 11-7 blocked-model enforcement (`gpt-6.1-astra`), Air-Gap runtime network blocker, hardware auto-prober, and interactive smoke benchmark harness.
   - `ui/` — Responsive cross-OS workstation shell + Studios A, B, C, D + Benchmark & Route Inspector (zero external CDN requests).
2. **Multi-Target Deterministic Compiler (`workstation/scripts/build_workstation.mjs`)**:
   - `_site/workstation/afos_workstation_full.html` (Unified 4-Studio Workstation + Router/Benchmark)
   - `_site/workstation/afos_workstation_airgap.html` (Zero-Trust strict CSP `connect-src 'none'` build)
   - `_site/workstation/afos_credit_terminal.html` (Slim Studio A)
   - `_site/workstation/afos_portfolio_studio.html` (Slim Studio B)
   - `_site/workstation/afos_publishing_desk.html` (Slim Studio C)
   - `_site/workstation/afos_slm_foundry.html` (Slim Studio D)
   - `_site/workstation/index.html`, `manifest.json`, `sw.js` (PWA + OPFS/Cache offline bundle)
3. **Offline Regression Golden Suite (`workstation/tests/golden_suite.test.mjs`)**:
   - 15+ deterministic parity tests covering credit ratings, PDIL rules, DCF/LMT waterfalls, portfolio limits, Monte Carlo VaR, OOXML/PDF binary headers, Air-Gap/SR 11-7 blocks, SLM eval scoring, and delta-patch bitemporal merges.
4. **Headless Browser Verification (`workstation/scripts/headless_smoke_check.py`)**:
   - Boots compiled targets offline in headless Chromium and asserts zero console/page errors, Air-Gap CSP enforcement, and cross-studio state handoffs.

### PRE_STAGED (Compressed Shards, Manifests & Delta Patches — No Single-File Cap)
1. `workstation/shards/shard_corporates_credit.json.gz`
2. `workstation/shards/shard_macro_portfolio.json.gz`
3. `workstation/shards/shard_publishing_templates.json.gz`
4. `workstation/shards/shard_slm_evals.json.gz`
5. `workstation/shards/manifest.json` & `workstation/shards/manifest.sha256` (bitemporal `as_of_ts` + SHA-256 verification)
6. `workstation/shards/sample_delta_patch.delta.json` (incremental earnings/spread delta patch pack)
7. `workstation/scripts/build_shards.mjs` & `workstation/bridge/shard-refresh.workflow.yml` (automated shard refresh pipeline)

### SCAFFOLDED_BRIDGE (Localhost Daemon & Native Cross-OS Desktop/Mobile Shell)
1. `workstation/bridge/openapi.yaml` — Standardized `afos-bridge` HTTP/WS contract (`127.0.0.1:8787`) abstracting Ollama, `llama.cpp`, Apple MLX, PyTorch QLoRA, and AFOS Python/Rust `core_kernel`.
2. `workstation/bridge/afos_bridge_server.py` — Immediately runnable zero-dependency Python 3.12 localhost bridge server.
3. `workstation/native/tauri/` — Tauri v2 (Rust) native shell (`Cargo.toml`, `tauri.conf.json`, `build.rs`, `src/main.rs`, `src/lib.rs`, `README.md`) exposing IPC commands for native shard streaming, OS keychain credential hooks, local Python/`uv`/MLX training job dispatch, and optional `adam_core` FFI.

---

## 4. Architectural Boundary Compliance

- `workstation` will be registered in `config/canonical_tree.yaml` (`tag: UI`) and regenerated into `machine_index.json` and `llms.txt` so `tests/unit/test_architecture_boundaries.py` and `scripts/build_machine_index.py --verify` remain green.
- `_site/` is already gitignored for generated static bundles.
- No Path A Python/Rust source files or protected PDIL/evaluator assets are modified.
