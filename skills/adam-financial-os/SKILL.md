---
name: adam-financial-os
description: Core architectural workflow, governance gatekeeper, Market Intelligence Evidence Gate v1.0, gated modular harness evolution, and safe code/credit execution guide for the ADAM Financial Operating System (AFOS v30.1.1, adamvangrover/adam). Use when writing or refactoring ADAM agents, evolving runtime harness modules (context, control, action, verification) or lifecycle hooks (pre-turn, post-tool, pre-stop), routing tasks across System 1 (AsyncAgentBase) and System 2 (TemplateAgentV30), enforcing Path A (Core) vs Path B (Lab) boundaries, authoring jsonLogic domain rules, emitting W3C PROV-O audit trails, applying 0.85/0.50 confidence tiers, or remediating P0 security quarantine findings.
---
# ADAM Financial OS (v30.1.1)

A repeatable workflow for extending, maintaining, evolving, and operating the ADAM Financial Operating System (`adamvangrover/adam`, package `adam-kernel`, v30.1.1) without violating its neuro-symbolic invariants, governance gates, or security perimeter.

## When to Use

  - Adding or modifying agents, orchestrators, schemas, or MCP tools in `adamvangrover/adam`.
  - Designing or evolving modular agent harness components (`h_ctx`, `h_ctrl`, `h_act`, `h_ver`) and lifecycle hooks (`pre-turn`, `post-tool`, `pre-stop`).
  - Routing tasks across System 1 (HiveMind Swarm) and System 2 (Neuro-Symbolic Planner DAG) via the Nexus Orchestrator.
  - Authoring deterministic credit/risk math in `jsonLogic` (`adam_os/contexts/governance/rules.jsonLogic`) instead of Python branches.
  - Producing auditable TMT, Leveraged Finance, or Market Intelligence analysis bounded by the Probabilistic-to-Deterministic Integration Layer (PDIL) and Market Intelligence Evidence Gate v1.0.
  - Remediating quarantined execution paths flagged by Code Hygiene and Security Gates.

## Step 0 - Orient and Classify

1.  Check the canonical machine context in order: `LLM_README.md` -> `AGENTS.md` -> `CONSTITUTION.md` -> `AGENT_CATALOG.md`. Use `llms.txt` and `machine_index.json` for the file map.

2.  Check `docs/AGENTS_KNOWLEDGE_BASE.md` for known failure patterns touching the target area.

3.  Check the active security status (`get_security_status` or the latest perimeter briefing). If the task touches a quarantined path (such as `src/antigravity_ide/server.py` or `services/webapp/client/pnpm-lock.yaml`), treat the task as a Sentinel (`AFOS-SNT-01`) remediation task and patch the vulnerability before building on top of it.

4.  Classify the task explicitly before writing code or analysis:

      - **Path A (Core product):** `core/agents/`, `core/engine/`, `core/credit_sentinel/`, `core/system/`, `adam_os/`, `adam_swarm/`, `adam_governance/`, `schemas/`, `rust_ext/`. Requires strict Pydantic I/O validation, defensive error handling, and W3C PROV-O provenance on every decision.
      - **Path B (The Lab):** `experimental/`, `research/`, `tinker_lab/`. Loose schemas allowed for rapid prototyping and offline harness evolution.
      - **UI Boundary:** `frontend/`, `services/webapp/`, `showcase/`. Presentation only; never holds business logic.
      - **System 1 (Neural Swarm):** `AsyncAgentBase` in `core/system/`, `adam_swarm/`. Use for fast, stateless, event-driven pub/sub intake and alerting (SEC EDGAR, 8-K feeds, market telemetry).
      - **System 2 (Neuro-Symbolic Graph):** `TemplateAgentV30` in `core/engine/`, `core/agents/`. Use for stateful, multi-step Temporal DAG workflows (underwriting, capital structure, Base/Bull/Bear scenarios, covenant headroom, ratings).

## Step 1 - Respect Architectural Boundaries and Invariants (A-J)

  - **No Path B in Path A:** Never import `experimental/`, `research/`, or `tinker_lab/` into Path A. Promote Lab code only by rewriting it to Path A standards with Pydantic schemas, PROV-O traces, and adversarial tests.

  - **Nexus is the sole dispatcher:** Agents never instantiate or call other agents directly. Emit a peer request in `AgentOutput.metadata` and let Nexus (`core/engine/orchestrator.py`) dispatch it:

    ```json
    {"metadata": {"next_step": "invoke_surveillance", "query": "verify_covenant_compliance"}}
    ```

  - **Invariant A (PDIL):** LLMs may propose formulas, but authoritative financial calculations must execute inside `jsonLogic`, deterministic Rust kernels (`rust_ext/`), or declared Path A MCP tools (`financial_statement_parser`, `covenant_headroom_calculator`, `arbitration_calculator`).

  - **Invariant B-E (Governance and Provenance):** Every state-changing operation passes the governance plane, receives a risk classification, produces an immutable event, and records a `prov_o_audit_trail` entry.

  - **Invariant F (Frozen Context):** Fetch context just-in-time from Qdrant by reference. Frozen analytical context never mutates mid-decision.

  - **Invariant G-H (Rust and Generated Artifacts):** Rust kernels must be deterministic and independently testable. Never hand-edit generated build artifacts or lockfiles (`pnpm-lock.yaml`, `uv.lock`); regenerate them via package managers or `maturin`.

  - **Invariant I-J (Externalized Policy and Adversarial Testing):** Prompts live in `prompt_library/` and policy rules live in versioned YAML/`jsonLogic`. Tests must cover both happy paths and adversarial inputs.

## Step 2 - Changing or Adding an Agent

1.  Locate the agent in `AGENT_CATALOG.md`:

      - `nexus` (`core/engine/orchestrator.py`): Runtime orchestration, parallel dispatch, Temporal state.
      - `planner` (`core/engine/`): Decomposes goals into acyclic execution DAGs.
      - `AFOS-UWR-01` (`core/agents/underwriting_agent.py`): TMT/LevFin obligor credit evaluation. Must compute dual obligor PD (Model Alpha and Model Beta) and never bespoke facility-level PD (facility PD derives from structural rating maps + LGD).
      - `AFOS-CMP-01` (`core/agents/compliance_agent.py`): Regulatory capital and model risk. Must evaluate bidirectional divergence against threshold theta and verify downside spread before allocating a capital buffer.
      - `surveillance` (`core/agents/`): Continuous distress telemetry, covenant breach probability, liquidity runway.
      - `AFOS-SNT-01` (`core/credit_sentinel/sentinel.py`): Security guard, threat detection, quarantine owner, and PROV-O attestation. Aborts (`< 0.50`) if a payload lacks `jsonLogic_version` or contains hallucinated corporate entities, unsourced metrics, or synthetic market data.
      - `credit_sentinel` (`core/credit_sentinel/`): Distressed debt (ICAT, covenant testing, workout recovery).
      - `architect_jules` (`core/agents/architect_agent.py`): Repo architecture, refactoring, scaffolding, and UI/backend isolation.

2.  Subclass `AsyncAgentBase` (System 1) or `TemplateAgentV30` (System 2) and enforce the canonical I/O contract:

    ```python
    class AgentInput(BaseModel):
        query: str
        context: Dict[str, Any] = {}
        tools: List[str] = []

    class AgentOutput(BaseModel):
        answer: str
        sources: List[str] = []
        confidence: float  # 0.0 to 1.0
        metadata: Dict[str, Any] = {}
        prov_o_audit_trail: List[Dict[str, Any]] = []
    ```

3.  Preserve documented `state_schema` keys (`agent_role`, `prov_o_audit_trail`, etc.) and register updates in `AGENT_CATALOG.md`, `AGENTS.md`, and `machine_index.json`.

## Step 3 - Authoring Domain Logic in jsonLogic

1.  Encode covenants, financial ratios, thresholds, and risk weights in `adam_os/contexts/governance/rules.jsonLogic` rather than Python `if/else` statements.
2.  Evaluate rules via `adam_os/contexts/governance/engine.py`, bump `jsonLogic_version`, and attach `jsonLogic_version` to every output payload and PROV-O entry.
3.  Write unit tests for pass, fail, exact boundary equality, missing variables, and divide-by-zero guards.

## Step 4 - W3C PROV-O, Confidence Gating & Market Intelligence Evidence Gate v1.0

1.  Append a structured PROV-O activity record to `prov_o_audit_trail` for every material decision, backed by retrievable evidence records (`publisher`, `canonical_uri`, `valid_time`, `publication_time`, `retrieval_time`, `artifact_sha256`, `freshness_status`). A bare URN is a pointer, not evidence.

2.  **Market Intelligence Evidence Gate (v1.0):**
      - **No Source, No Claim:** Bind every `[OBSERVED]` claim to a retrievable, hashed source artifact or explicitly mark it `[PENDING]`.
      - **Epistemic Anti-Promotion:** Use strict tags (`[OBSERVED]`, `[CALCULATED]`, `[MODEL EST.]`, `[PENDING]`, `[REJECTED]`). Never promote `[MODEL EST.]` or `[PENDING]` via confidence or consensus.
      - **Series & Methodology Integrity:** Never equate distinct vendor series, valuation bases (offer vs. diluted cap), or default methodologies (payment vs. LME-inclusive).
      - **Independent Reproduction:** Every `[CALCULATED]` metric emits `formula`, `input_refs`, `units`, and `rounding`.
      - **Extraordinary Claims:** Leadership changes, SEC/regulatory actions, defaults, LMEs, and IPOs require primary-source corroboration where available.
      - **Catalyst State Machine:** Track catalysts across `SCHEDULED -> RELEASED -> OBSERVED -> ANALYZED -> RESOLVED`; completed events cannot remain `SCHEDULED` in EOD outputs.
      - **Authority Invariant:** Research conclusions and stated confidence scores never authorize capital deployment or substitute for empirical Layer 3 calibration.

3.  Gate execution strictly on `confidence` (minimum across critical-path DAG nodes) and non-compensatory Layer 0 status:
      - **Autonomous (`C >= 0.85` & `Layer 0 = PASS`):** Execute low- and medium-impact actions only.
      - **HITL Required (`0.50 <= C < 0.85` or `Layer 0 = HOLD`):** Pause node execution and emit a human review request with supporting evidence.
      - **Hard Abort (`C < 0.50` or `Layer 0 = FAIL`):** Halt workflow and record an immutable failure event.
      - **Mandatory Overrides:** High-impact actions (credit decision, rating action, capital allocation, publish, merge, deploy, delete) always require HITL. Quarantined modules require Sentinel (`AFOS-SNT-01`) clearance plus HITL regardless of confidence.

## Step 5 - P0 Security Checklist and Verification

  - Never use `pickle.load()`; always use `core.security.safe_unpickler.safe_load()`.
  - Never use `eval()`, `exec()`, or user-driven dynamic imports (`importlib`, `__import__`).
  - Confine all file paths against an allow-listed root directory: resolve with `Path.resolve()`, verify `resolved.is_relative_to(allowed_root.resolve())`, and reject `..`, URL-encoded traversal (`%2e%2e`), null bytes, absolute paths, and symlink escapes.
  - Never include secret values, lengths, or formats in code, prompts, logs, or commits; reference secret-store identifiers only.
  - Run `uv sync` and `uv run pytest tests/ -v --strict-markers` before concluding any code task.

## Step 6 - Gated Modular Harness Evolution (arXiv:2611.22299)

Treat runtime reliability as code-level harness engineering rather than prompt accumulation. Keep the inner execution loop in Path A (`core/engine/harness/`) and the outer self-improvement loop strictly isolated in Path B (`experimental/harness_evolution/`).

### Inner Loop: 4 Scoped Path A Modules and Lifecycle Hooks

  - **`h_ctx` (Context & State):** Separate working memory (current DAG state) from experiential memory (`AGENTS_KNOWLEDGE_BASE.md` failure signatures). Compact or mask stale observations without mutating frozen Qdrant reference context (Invariant F), enforce catalyst state freshness against report timestamps, and run intermediate memory-invariant drift checks.
  - **`h_ctrl` (Agent Control):** Wire `pre-turn` hooks into Nexus (`core/engine/orchestrator.py`) for deterministic turn budgets, repetitive loop breakers, System 1 vs. System 2 delegation, and specialist task-class routing.
  - **`h_act` (Action Interface / ACI):** Wrap Path A MCP tools with `post-tool` hooks for stdout/payload truncation, structured error parsing, and task-agent bottleneck self-reporting logged to trajectory metadata.
  - **`h_ver` (Verification & Recovery):** Intercept stop/commit signals via a `pre-stop` hook to block empty or unverified exits, enforce evidence SHA-256 presence, epistemic anti-promotion, and `jsonLogic` / `AFOS-SNT-01` attestation, apply confidence gating, and route failures back to `h_ctx` for bounded self-repair.

### Outer Loop: 4-Stage Gated Evolution (Path B Only)

1.  **Diagnose:** Inspect raw multi-turn trajectories, `prov_o_audit_trail` logs, verifier error signatures, and ACI self-reports.
2.  **Propose:** Enforce block-coordinate updates—patch exactly ONE module (`h_ctx`, `h_ctrl`, `h_act`, `h_ver`) or lifecycle hook per iteration under a strict complexity and prompt-bloat budget.
3.  **Validate:** Screen candidates in an offline Layer 3 trace-replay simulator (`scripts/eval_decision_assurance.py`) before live sandboxes. Verify newly added code executes with net positive gain (no dead code), zero regression on held-out splits, and Pareto solve-rate vs. token efficiency.
4.  **Deploy:** Emit a W3C PROV-O record with diff hash and Pareto metrics, and open a HITL-gated PR for Path A promotion. Never auto-merge into Path A.

### Anti-Gaming and Evaluator Isolation

  - Cryptographically hash (SHA-256) `h_ver` verification hooks and golden evaluation datasets as read-only during outer-loop runs.
  - Any candidate patch attempting to modify evaluator logic, suppress logs, or weaken `AFOS-SNT-01` or `jsonLogic` thresholds triggers an immediate hard abort (`C < 0.50`).

## Gotchas

  - Do not overwrite the repository-root `mcp.json` with a client MCP config. The root `mcp.json` is ADAM's Path A deterministic tool registry; client MCP configs belong in `.cursor/mcp.json` or `.mcp.json` pointing to `server/adam_context_mcp/adam_mcp_server.py`.
  - Never cite project-stated benchmark scores (such as FinanceBench figures) as independently verified results; always qualify them as stated in project documentation.
  - Do not rely on `RULES.md` prompt reflection to prevent premature exits, stale catalysts, or tool loops; enforce those behaviors in Path A lifecycle hooks (`pre-turn`, `pre-stop`) instead.
