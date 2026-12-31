# Deprecations & Moves Ledger

Append-only log of everything v30.next deprecates, moves or wraps. Nothing listed here was deleted:
legacy material is kept in place or moved with `git mv` so history is preserved. Removal of any deprecated
item needs its own Tier 2 approved PR (Sprint 1+).

| Status | Meaning |
|:-------|:--------|
| `DEPRECATED` | Still present and working; new work must use the replacement. |
| `MOVED` | Relocated with `git mv`; history follows the file. |
| `WRAPPED` | Kept as-is behind a new contract (port / profile / generator). |
| `ARCHIVED` | Read-only reference material; not loaded at runtime. |

## Sprint 0 (branch `release/v30.next`, 2026-11-29)

| # | Item | Status | Replacement / new location | Notes |
|:-:|:-----|:-------|:---------------------------|:------|
| D-001 | v30.1 `LLM_README.md`, `CONSTITUTION.md` text | ARCHIVED | `docs/legacy/boot_docs_v30.1/` | Root files rewritten as the v30.next boot chain; v30.1 constitution articles retained verbatim as Part III. `AGENTS.md`, `AGENT_CATALOG.md`, `docs/AGENTS_KNOWLEDGE_BASE.md` were extended in place (new §0 / header), legacy sections kept. |
| D-002 | 12 legacy ADRs in `docs/adr/` | MOVED → ARCHIVED | `docs/adr/legacy/` (via `git mv`); superseded by ADR-001…004 | Mapping below. |
| D-003 | Curated `llms.txt` (v30.1) and hand-maintained `machine_index.json` → `directory_map` | MOVED / WRAPPED | `docs/legacy/llms_v30.1.txt`; both outputs now generated from `config/canonical_tree.yaml` by `scripts/build_machine_index.py` | Existing `machine_index.json` keys are preserved; generator adds `boot_chain`, `canonical_tree`, `legacy_root_map`. |
| D-004 | `rust_ext/` crate | MOVED | `rust/adam_core/` (package `adam_core`, Python module still `rust_ext`) in Cargo workspace `rust/Cargo.toml`; lockfile `rust/Cargo.lock` (moved, then updated by cargo) | Sources unchanged (`pdil_gate.rs`, `risk.rs`, `stress.rs`, `statistics.rs`, `portfolio.rs`, `error.rs`, `lib.rs`). `pyproject.toml` maturin `manifest-path` updated. `.cargo/config.toml` points PyO3 at the uv venv Python (3.11+). `rust_ext/__init__.py` remains as the maturin mixed-layout Python package shim so `import rust_ext` keeps working. |
| D-005 | `docker-compose.yml`, `docker-compose.infra.yml`, `docker-compose.agents.yml` | DEPRECATED (kept, header added) | `deploy/compose.yml` profiles `core` (api, worker, core-engine), `infra` (db, timescaledb, qdrant, redis, temporal, neo4j), `swarm` (system1_swarm, system2_dag, system3_quant), `ui` (client, v24-dashboard), `lab` (lab-sandbox) | ADAM-built services start via `deploy/entrypoint_guard.sh` (kill latch → exit 2). Cross-profile `depends_on` are `required: false`. `system3_quant` host port is now `${ADAM_QUANT_PORT:-50052}` (50051 is `core-engine`). The duplicated `timescaledb` key in `docker-compose.yml` resolves to its later definition (`unified_ledger` + `init.sql`); that duplicate already made `docker compose -f docker-compose.yml config` fail before Sprint 0. |
| D-006 | Missing canonical roots | WRAPPED (placeholders) | `src/adam/domains/`, `lab/`, `deploy/`, `apps/studio/` with READMEs | No legacy code migrated (Sprint 1 harvest). Sprint 2 salvage candidates: `src/adam/core/state_manager.py` → `h_ctx`, `src/adam/core/optimizers.py` → `h_ctrl` (left in place, unchanged). |
| D-007 | Market Mayhem 2026-11-25 acceptance kit | NEW (unsealed fixture) | `reports/market_mayhem/2026-11-25/` | Built from capsule §4/§6.1 only: PDIL JSON verbatim, prov.json EvidenceEnvelope v2 header, CSV with `PENDING` values (no market data). CSS fix not supplied — TODO. `uv run adam slice` returns HOLD (2). |

### D-002 ADR archive mapping

| Archived ADR (`docs/adr/legacy/`) | Superseded by |
|:----------------------------------|:--------------|
| `ADR-0001-Decision-Centric-Architecture.md` | ADR-001 |
| `ADR-0001-core-orchestration-decoupling.md` | ADR-001 |
| `ADR-0001-deterministic-policy-engine.md` | ADR-002 |
| `ADR-0002-event-sourcing-core.md` | ADR-002 |
| `ADR-0002-temporal-workflow-hardening.md` | ADR-002 |
| `ADR-0003-Swarm-Environment.md` | ADR-003 |
| `ADR-0003-portable-async-adversarial-swarm.md` | ADR-004 |
| `ADR-0004-harness-telemetry-and-managed-loops.md` | ADR-004 |
| `ADR-0005-predictive-tail-scenarios-in-world-models.md` | ADR-003 |
| `ADR-0006-dual-plane-architecture.md` | ADR-004 |
| `ADR-0007-dynamic-in-context-code-evolution.md` | ADR-001 |
| `adam_v30_next_genesis_capsule_adr_0001.md` | ADR-001, ADR-003, ADR-004 (maintained copy: `docs/ADAM_V30_NEXT_GENESIS_CAPSULE.md`) |

Generated dashboards `showcase/dashboards/index_all.html` and `adam_neural_browser_index.html` still link the
old `docs/adr/ADR-000*` paths; they are generated artifacts and will be refreshed by their generators in Sprint 1.

## Sprint 1 Wave 1 (v30.3 Root Hygiene, 2026-12-30)

| # | Item | Status | Replacement / new location | Notes |
|:-:|:-----|:-------|:---------------------------|:------|
| D-008 | `architect_output/` | MOVED → ARCHIVED | `archive/snapshots/architect_output/` (via `git mv`) | Historical March–April 2026 daily-build markdown outputs; zero runtime/CI references. |
| D-009 | `architectural_map.md`, `README_v30.md`, `tinker_lab_summary.md` | MOVED → ARCHIVED | `archive/snapshots/legacy_root_docs_v30_1/` | Superseded by v30.3 `README.md`, `docs/OVERVIEW.md`, and boot chain (`LLM_README.md` → `AGENTS.md`). |
| D-010 | Full v30.1 `README.md` long-form reference | MOVED | `docs/OVERVIEW.md` | Root `README.md` streamlined to a concise v30.3 executive front door; full prose preserved verbatim. |
| D-011 | 37 stray root screenshots, scratch logs, empty `secret.env`, and one-off debug scripts | REMOVED (Tier 2 PR) | Recoverable from tag `v30.3.0` (`df743ee`) | Zero code/CI references verified prior to removal; `secret.env` added to `.gitignore`. |
| D-012 | Stale branch `release/v30.next` (`82f90c88`) | REMOVED | `main` + `release/v30.3` | 276+ commits behind `main`; retired to prevent stale-target PRs. |


