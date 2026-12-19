# REPO_MAP

Terse, factual map of this repository for new contributors and for models ingesting the repo.
If this file disagrees with code, the code wins — fix this file.

Companion docs: [README.md](README.md) (overview, diagrams, glossary) · [AGENTS.md](AGENTS.md) (agent contract) ·
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (request flow) · [docs/TEMPLATES.md](docs/TEMPLATES.md) (template library) ·
[docs/setup_guide.md](docs/setup_guide.md) (per-slice setup).

## 1. Canonical tree

| Path | Role | Status |
|---|---|---|
| `src/adam/core/` | v30.next Path A kernel: ports, adapters, CLI, Nexus, harness, provenance | **canonical** |
| `src/adam/domains/` | Pluggable Path A domain packs | canonical |
| `core/` | Existing live Python runtime: agents, engines, schemas, governance | transitional Path A; harvest target is `src/adam/core/` |
| `core/agents/` | Live agent implementations (`AgentBase` subclasses) | transitional; harvest target is `src/adam/core/` |
| `core/agents/templates/` | Live reference agent templates | transitional; harvest target is `src/adam/core/` |
| `core/engine/` | Live orchestration (`MetaOrchestrator`), graphs, consensus, simulation | transitional; harvest target is `src/adam/core/` |
| `core/schemas/` | Current Pydantic contracts (`agent_schema.py` = agent I/O) | live contract; canonical location is being harvested |
| `core/governance/` | Live policy, invariants, risk classes, approval, immutable ledger | transitional; harvest target is `src/adam/core/` |
| `core/provenance/` | Live W3C PROV-O helpers, hashing, lineage | transitional; harvest target is `src/adam/core/` |
| `core/config/` | Live typed config models (`models.py`: `RouterConfig`, `BLOCKED_MODELS`) | transitional; harvest target is `src/adam/core/` |
| `core/v30_architecture/` | Live v30 forward path: async NeuralMesh agents + Rust core | transitional runtime; see canonical tree |
| `config/` | YAML/JSON config registry (see §3) | canonical contract |
| `schemas/` | JSON Schemas (agent, context, event, evaluation, ...) | canonical contract |
| `assets/` | Externalized prompts and JSONLogic rule artifacts | canonical |
| `services/webapp/` | Flask API + React client (`client/`) | runtime |
| `server/` | MCP server (`server/server.py`, tools listed in `mcp.json`) | runtime |
| `rust_ext/`, `core/rust_pricing/`, `adam-core/` | Rust kernels (see §6) | optional runtime slices |
| `tests/` | pytest: `unit/` (module), `regression/` (bug seams), `evals/` (datasets + `run_accuracy.py`), `integration/`, domain dirs | canonical |
| `scripts/` | CLI / maintenance / generators | tooling |
| `docs/` | Long-form docs, ADRs | docs |
| `docs/TEMPLATES.md` | Template library catalog: doc, brand/product, newsletter, terminal, prompt and code templates (starting points, not canonical) | docs |
| `docs/CONTINUATION_PROMPTS.md` | Copy-paste prompts for the next agent sessions (quarantine, edition backfill, terminals, showcase, PR backlog) | docs |
| `showcase/` | All static HTML (GitHub Pages root). `showcase/dashboards/` = former root-level dashboards; catalog `showcase/dashboards/index.html` + `manifest.json` (rebuild: `scripts/build_dashboard_manifest.py`) | presentation |
| `data/` | Seed data, ledgers, telemetry | data |
| `core/zero_trust/` | Live zero-trust ingestion gateway, schema bounds, triangulated feed consensus | transitional Path A; harvest target is `src/adam/core/` |
| `archive/` | Historical scripts; `archive/snapshots/` = learning snapshots (§7) | not imported |

Root `index.html` is the only HTML page at the repo root. Generated "Index of" repo-browser pages are
written only to `showcase/browser/` (git-ignored; `scripts/generate_directory_indexes.py`), never inside
source directories.

## 2. Entry points

| Entry point | Location | Contract |
|---|---|---|
| `MetaOrchestrator.route_request(query, context)` | `core/engine/meta_orchestrator.py` | Routes a query via `Route` enum + `OrchestratorConfig`; async |
| `AgentBase.execute(...)` | `core/agents/agent_base.py` | Agent execution; every subclass `execute` is wrapped at class creation (`__init_subclass__`) to run the JSONLogic logic layer + swarm logging |
| Flask API `create_app()` | `services/webapp/api.py` | `/api/v23/analyze` → `MetaOrchestrator.route_request`; `/api/credit/*`, `/api/consensus`, ... |
| CLI | `scripts/run_adam.py`, `core/main.py` | Graph run from the command line |
| MCP server | `server/server.py` | Tool surface for MCP clients |
| v30 swarm | `core/v30_architecture/python_intelligence/orchestrator/v30_orchestrator.py` | NeuralMesh `BaseAgent` contract (see §5) |

### v30 forward path (first-class)

| Entry | Path |
|---|---|
| Swarm runner (FastAPI :8001) | `core/v30_architecture/python_intelligence/agents/swarm_runner.py` |
| NeuralMesh bridge (FastAPI :8000) | `core/v30_architecture/python_intelligence/bridge/neural_link.py` |
| `EACIOrchestrator.process_intent_async` | `core/v30_architecture/python_intelligence/orchestrator/v30_orchestrator.py` |
| Docs | `core/v30_architecture/README.md` |

## 3. Config registry (`config/`)

| File | Purpose |
|---|---|
| `llm_routing.yaml` | Model routing tiers; `routing_tiers.tier_1_primary_system2.model_id` overrides the orchestrator default; SR 11-7 registry |
| `model_registry_v3.yaml` | Harness v3.0 5-tier model registry (v2026-12-11: T0/T1/T1-P/T2/T3/T4), family/VPC/license metadata (`RouterConfig.model_registry_v3`) |
| `agents.yaml` | Agent registry / per-agent config |
| `agent_schema.yaml` | Confidence-tier thresholds (autonomous / HITL / abort) + role constraints |
| `default_universe_metadata.yaml` | Sector/leverage/rating per symbol for crisis positions; each entry `source` or `_estimated: true` |
| `orchestration.yaml`, `workflow.yaml` | Orchestrator and workflow settings |
| `governance_policy.yaml` | Restricted endpoints, roles, risk levels |
| `system.yaml`, `settings.yaml`, `config.yaml` | General system settings |
| `api.yaml`, `data_sources.yaml` | External API and data-source settings (no secrets in git) |
| `knowledge_graph*.yaml` | Knowledge-graph connection and schema |
| `logging.yaml`, `telemetry.yaml` | Logging / telemetry |
| `black_swan_scenarios.yaml` | Stress scenarios |
| `covenants/` | Covenant rule definitions |
| `Adam_v*_Portable_Config.json` | Historical portable configs (reference only) |

## 4. Governance contexts

| Context | Where |
|---|---|
| Confidence tiers: ≥0.85 autonomous, 0.50–0.8499 HITL, <0.50 abort | `AGENTS.md` §3 |
| SR 11-7 blocked models (`BLOCKED_MODELS`, `SR11_7_BLOCKED_MODEL_ERROR`) | `core/config/models.py`, enforced in `MetaOrchestrator` |
| Architectural invariants A–J | `AGENTS.md` §7, `core/governance/invariants.py` |
| Endpoint policy / RBAC | `config/governance_policy.yaml`, `core/governance/policy.py` |
| Provenance (W3C PROV-O) | `core/provenance/`, `core/provenance/audit_ledger.py`, `schemas/audit_record.schema.json`, `AgentOutput.provenance_trace` |
| Logic-as-data (JSONLogic) | `assets/`, `assets/rules/arbitration_decision_v30.1.2.json`, `AgentBase.evaluate_logic_layer` |
| Harness v3.0 (Layer 0, delegation, telemetry) | `core/engine/harness/{layer0,delegation,arbitration,telemetry}.py`, `docs/HARNESS_V3.md` |
| `_estimated: True` | Marks fabricated / placeholder values in config and outputs (convention, not linted) |

## 5. Contracts

- Agent I/O: `core/schemas/agent_schema.py` (`AgentInput`, `AgentOutput`). Single source of truth; `core.agents.agent_base` re-exports it.
  `AgentOutput.provenance_trace` is a list of `ProvenanceHeader` (default `[]` = ungrounded; `check_grounding()` is False).
- System 2 template: `core/agents/templates/v30_template_agent.py::TemplateAgentV30` (override `analyze`; confidence tiers from `config/agent_schema.yaml`).
- `PydanticAgentBase.execute`: `AgentInput` in → `AgentOutput` out; any other call shape → `AgentOutput.model_dump()`.
- v30 NeuralMesh agents (`core/v30_architecture/python_intelligence/agents/base_agent.py`) are System 1 actors: `run()` loop + `emit(packet_type, payload)` → `NeuralPacket`. Deliberately not `AgentInput`/`AgentOutput`; see `core/v30_architecture/README.md` (contract + audit).
- JSON Schemas for cross-runtime use: `schemas/*.schema.json`.

## 6. Rust slices

| Crate | Path | Notes |
|---|---|---|
| `adam-core` | `adam-core/` | Fixed-point arithmetic, memory admission/provenance. Only Rust memory implementation; `cargo test --manifest-path adam-core/Cargo.toml` |
| `rust_ext` | `rust_ext/` | PyO3/maturin extensions |
| `rust_pricing` | `core/rust_pricing/` | Pricing kernel |
| `adam_core_engine` | `core/v30_architecture/rust_core/` | v30 Rust core |
| `adamos_kernel` | `core/experimental/adamos_kernel/` | Kernel prototype (the only crate in CI) |

## 7. Snapshot index

Versioned codebases are kept as learning snapshots under `archive/snapshots/<name>/`, each with a `SNAPSHOT.md`.
They are not imported by live code and are excluded from ruff (`[tool.ruff] exclude`), pytest (`norecursedirs`)
and the unit-test CI path filter.

| Snapshot | Location | Pulled into live tree |
|---|---|---|
| `afos_v3` | `archive/snapshots/afos_v3/` | `core/engine/prov_o_consensus.py`, `core/zero_trust/` (all code) |
| `adam_v24` | `archive/snapshots/adam_v24/` | `data/schemas/unified_ledger_bitemporal.sql` |
| `ufos` | `archive/snapshots/ufos/` | — |
| `tinker_lab` | `archive/snapshots/tinker_lab/` | — (`tinker-cookbook` submodule path moved) |
| `experimental` | `archive/snapshots/experimental/` | — (`core/experimental/` is separate and live) |
| `adam-core` | `adam-core/` (retained) | Optional Rust runtime slice, see §6 |

Consensus engines in `core/`: `consensus_engine.py` (weighted agent-vote arbitration + HITL),
`consensus_engine_v2.py` (memory-matrix house view), `risk_consensus_engine.py` (SNC risk),
`prov_o_consensus.py` (PROV-O disjoint-root corroboration), `core/zero_trust/triangulated_consensus.py` (3-feed outlier rejection + lockdown).

## 8. Run

```bash
uv venv --python 3.12 && uv sync --extra data-science --extra orchestration
.venv/bin/python -m pytest tests/ -q
.venv/bin/python tests/evals/run_accuracy.py   # routing/entity accuracy vs. floors
.venv/bin/ruff check <files>
```
