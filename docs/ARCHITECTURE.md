# Architecture

Short module map. File locations: [`REPO_MAP.md`](../REPO_MAP.md). Agent rules: [`AGENTS.md`](../AGENTS.md).
Overview, diagrams and glossary: [`README.md`](../README.md#-system-architecture). Setup per slice:
[`setup_guide.md`](setup_guide.md). Presentation templates (brands, newsletters, terminals, prompts):
[`TEMPLATES.md`](TEMPLATES.md).

The request path below describes the **currently live transitional runtime**. The v30.next canonical
Path A kernel is `src/adam/core/`, as declared in `config/canonical_tree.yaml`; live `core/` modules remain
in place while they are harvested. New core work should use the canonical tree and its ports.

```
request ──► services/webapp/api.py (Flask)  /  scripts/run_adam.py  /  server/server.py (MCP)
                 │
                 ▼
     core/engine/meta_orchestrator.py :: MetaOrchestrator.route_request(query, context)
        1. SR 11-7 model gate (core/config/models.py::BLOCKED_MODELS)
        2. route = force_route | ROUTE_PATTERNS (ordered \b regex) | LOW
        3. handler(query, context)  ── unresolved entity ──► {"status": "clarification_needed"}
                 │
   ┌─────────────┼───────────────────────────────┬──────────────────────────┐
   ▼             ▼                               ▼                          ▼
 LangGraph     Family-office handlers          Agent registry           System 1 swarm
 graphs        (wealth / deal / execution /    (MEDIUM, LOW via         core/v30_architecture/
 core/engine/  market)                         AgentBase.execute)        (NeuralMesh packets)
 *_graph.py
   │
   ▼
 Deterministic engines: crisis/sector/contagion (core/engine/), valuation, Rust kernels
   │
   ▼
 AgentOutput (core/schemas/agent_schema.py) + provenance_trace ──► governance ledger (core/governance/)
```

## Layers

| Layer | Modules | Contract |
|---|---|---|
| Entry | `services/webapp/`, `server/`, `scripts/run_adam.py` | HTTP / MCP / CLI |
| Orchestration | `core/engine/meta_orchestrator.py`, `core/engine/semantic_router.py` | `Route` enum, `OrchestratorConfig` |
| System 2 agents | `core/agents/` (`AgentBase`, `PydanticAgentBase`, `templates/TemplateAgentV30`) | `AgentInput` → `AgentOutput` |
| Graphs | `core/engine/*_graph.py` (deep dive, crisis, red team, ESG, compliance, SNC, reflector) | state in → state diff out |
| Engines | `core/engine/` (consensus, crisis, sector impact, contagion), `core/credit_sentinel/` | deterministic, no LLM math |
| System 1 | `core/v30_architecture/python_intelligence/` | `BaseAgent.emit` → `NeuralPacket` |
| Ingestion | `core/zero_trust/` (gateway, schema bounds, triangulated consensus), `src/ingestion/` | Pydantic bounds; lockdown on disagreement |
| Governance | `core/governance/`, `config/governance_policy.yaml`, `src/pdil/` | risk class + immutable event per state change |
| Provenance | `core/provenance/`, `src/pdil/models.py::ProvenanceHeader` | `docs/PROVENANCE.md` |
| Rust | `adam-core/` (memory), `core/rust_pricing/`, `rust_ext/`, `core/v30_architecture/rust_core/` | `cargo test` |
| Presentation | `showcase/`, `frontend/`, `services/webapp/client/` | reads outputs only |

## Configuration

`config/*.yaml` is the registry (index in `REPO_MAP.md` §3). Key files: `llm_routing.yaml` (model tiers;
tier 1 overrides the orchestrator default), `agent_schema.yaml` (confidence tiers),
`default_universe_metadata.yaml` (crisis position metadata), `governance_policy.yaml`.
Rules: `assets/` JSONLogic.

## Operating cadences: pulses and supervised releases

This is the intended safety boundary for live monitoring and canonical change; it does not claim that a
complete automated release pipeline already exists.

| Lane | May do | Must not do |
|---|---|---|
| **Live pulse** | Ingest current news/market observations, validate source and freshness, append provenance, evaluate existing deterministic rules, and emit early warnings or `RISK_ALERT` telemetry for Nexus to route. | Rewrite canonical data, policy, model weights, patterns, rubrics, evaluator seals, versions, or gates. A pulse is an observation/alert path, not an online-learning or self-promotion path. |
| **Supervised release** | Review pulse history and reproducible evidence; prepare proposed updates to canonical data, weights, patterns, rubrics, sealed evaluations, versions, or gates; run the applicable deterministic and regression checks. | Promote its own proposals or bypass a protected-asset, Layer 0, or Tier 2 approval gate. |

Pulse evidence should use the existing `Observation` / `ObservationStore` and provenance contracts
([`PROVENANCE.md`](PROVENANCE.md)). Missing, stale, or unverified inputs remain explicitly pending or
rejected; they must not be promoted to observed evidence. Material rule changes remain data/config changes
with versioned deterministic evaluation, not LLM-authored calculations. A supervised release requires
authenticated human approval for Tier 2 changes and preserves the prior version for replay.

## Tests

| Dir | Purpose |
|---|---|
| `tests/unit/` | Module tests |
| `tests/regression/` | One seam test per fixed bug |
| `tests/evals/` | JSON datasets + `run_accuracy.py` (routing, entity) with accuracy floors |
| `tests/integration/`, `tests/<domain>/` | Cross-module and domain suites |
