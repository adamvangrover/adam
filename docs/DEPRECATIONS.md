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

## Sprint 1 — World Model Consolidation Audit (2026-12-26)

Audit of legacy simulation modules against the unified `core/engine/world_model/` (`AdamWorldModel`)
fidelity tiers (`L0_DETERMINISTIC`, `L1_PFN`, `L2_SWARM`, `L3_FULL`). Per ledger policy, nothing is
deleted without a deprecation entry and Tier 2 sign-off; items below remain in place so existing
imports and unit tests stay non-breaking.

| # | Item | Classification | Status | Replacement / target | Notes |
|:-:|:-----|:---------------|:-------|:---------------------|:------|
| D-008 | `core/simulations/` — deterministic domain & stress modules (`Stress_Testing_Simulation.py`, `crisis_generator.py`, `world_model.py`, `comprehensive_credit_simulation.py`, `distressed_credit_pricing_simulation.py`, `Credit_Rating_Assessment_Simulation.py`, `Portfolio_Optimization_Simulation.py`, `Regulatory_Compliance_Simulation.py`, `Fraud_Detection_Simulation.py`, `Merger_Acquisition_Simulation.py`, `Investment_Committee_Simulation.py`) | (a) Absorbed into `L0_DETERMINISTIC` | DEPRECATED (kept) | `core/engine/world_model/` (`Fidelity.L0_DETERMINISTIC`) | Deterministic scenario & credit stress runs route through `AdamWorldModel.simulate(..., fidelity=Fidelity.L0_DETERMINISTIC)`. |
| D-009 | `core/simulations/` — multi-agent wargame / macro modules (`financial_wargame_engine.py`, `sovereign_conflict.py`, `unified_banking_sim.py`) | (a) Absorbed into `L2_SWARM` / `L3_FULL` | DEPRECATED (kept) | `core/engine/world_model/` (`Fidelity.L2_SWARM`, `Fidelity.L3_FULL`) | Emergent multi-actor dynamics consolidate behind `MiroFishSwarmEngine` adapters in `AdamWorldModel`. |
| D-010 | `core/simulations/` — experimental quantum, RL & UI-builder prototypes (`adam_van_grover_search.py`, `avg_search.py`, `market_oracle.py`, `quantum_monte_carlo.py`, `align_future_simulator.py`, `alpha_finance.py`, `client_simulation_builder.py`) | (b) Archive to `archive/` | DEPRECATED (slated for `archive/simulations/`) | `archive/simulations/` (Tier 2 `git mv`) | Referenced by existing showcase scripts and unit tests (`test_avg_search.py`, `test_adam_van_grover_search.py`); keep in place until import migration. |
| D-011 | `core/experimental/quantum_swarm_poc.py` | (b) Archive to `archive/` | DEPRECATED (slated for `archive/snapshots/experimental/`) | `core/engine/world_model/` (`Fidelity.L2_SWARM` / `L3_FULL` with seeded state) | Path B lab POC combining QMC + MiroFish; kept in place for `tests/unit/test_quantum_swarm_poc.py` until Tier 2 archive move. |
| D-012 | `tests/simulation_panic_room.py` (referred to as `simulation_panic_room.py`) | (a) Absorbed into `L0_DETERMINISTIC` test coverage | RETAINED (test suite) | `tests/simulation_panic_room.py` + `tests/unit/test_world_model.py` | Lives under `tests/`, not repo root; active pytest stress harness for `MarketSentimentAgent` credit-dominance overrides. |
| D-013 | `core/engine/swarm/hive_mind.py` (`HiveMind`) | (a) Absorbed into `L2_SWARM` / `L3_FULL` | DEPRECATED (kept) | `core/engine/world_model/` (`MiroFishSwarmEngine` via `AdamWorldModel`) | Superseded by `AdamWorldModel` + `MiroFishSwarmEngine` for swarm orchestration; retained for `MetaOrchestrator.hive_mind` and `tests/unit/test_swarm_architecture.py` backward compatibility. |


