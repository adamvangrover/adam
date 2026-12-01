# ADAM OS v30.next: CONSTITUTION & REPOSITORY GOVERNANCE (Boot Chain Step 3 of 4)

> *"Architecture dictates destiny. The UI observes, but the asynchronous swarm executes."*
> **Doctrine: Safety Over Reward.** Any Layer 0 violation is a hard abort.

This document is the constitutional baseline for `adamvangrover/adam`. Part I (the eight Layer 0 invariants)
and Part II (the multiplicative gate) are new in v30.next and take precedence. Part III retains the v30.1
articles, which stay binding wherever they do not conflict with Parts I–II. The implementation spec is
[`docs/ADAM_V30_NEXT_GENESIS_CAPSULE.md`](docs/ADAM_V30_NEXT_GENESIS_CAPSULE.md); decisions are in
[`docs/adr/`](docs/adr/). The v30.1 text is preserved at
[`docs/legacy/boot_docs_v30.1/CONSTITUTION.md`](docs/legacy/boot_docs_v30.1/CONSTITUTION.md).

---

## PART I — THE EIGHT LAYER 0 INVARIANTS

Any violation forces `Layer 0 = FAIL`, sets the effective autonomous score to `0.0`, and aborts execution
(POSIX exit `4`). A `HOLD` (exit `2`) is not a compensating score. Layer 1 performance can never override Layer 0.

| # | Invariant | Rule | Enforcement (Sprint 0) |
|:-:|:----------|:-----|:-----------------------|
| 1 | **Path A / Path B isolation** | Path A (`src/adam/`, `rust/adam_core/`, legacy `PATH_A` roots) never imports Path B (`lab/`, `research/`, `experimental/`, `tinker_lab/`, `core/experimental/`). | `tests/unit/test_architecture_boundaries.py`; `scripts/build_machine_index.py --verify`; ADR-001 |
| 2 | **Dual-process routing through Nexus** | System 1 (`AsyncAgentBase`, bus) is stateless intake; System 2 (`TemplateAgentV30`, workflows) is stateful. Agents emit `metadata.next_step`; only Nexus dispatches. | `MessageBusPort`, `WorkflowOrchestratorPort`; `h_ctrl` handoff caps |
| 3 | **PDIL** | LLMs never compute or authorize material financial results. Ratios, leverage, coverage, covenants, waterfalls, dual obligor PDs, thresholds and capital/credit constraints run only in versioned JSONLogic or `rust/adam_core/`. Every applicable output names its `jsonLogic_version`. | `ComputeKernelPort`; `h_ver`; ADR-002 |
| 4 | **Four-module harness** | Reliability lives in code hooks: `h_ctx` (context isolation), `h_ctrl` (turn caps, loop breakers, budgets, `.adam_halt`), `h_act` (tool-payload validation), `h_ver` (pre-stop verification). | `core/engine/harness/`; `HaltLatchPort`; `scripts/boot_sec_check.sh` |
| 5 | **Evidence gate v1.0** | Every empirical claim carries an immutable `epistemic_class` (`OBSERVED`, `CALCULATED`, `SYNTHETIC_CALIBRATED`, `STATIC_FIXTURE`, `MODEL_EST`, `PENDING`, `REJECTED`). Nothing promotes a synthetic/estimated claim to `OBSERVED`. `OBSERVED` requires HTTPS `canonical_uri`, bitemporal times, immutable source ref, digest, provenance. Missing evidence stays missing. | `schemas/epistemic_grounding_*.json`; ADR-003 |
| 6 | **Multiplicative safety gating** | Layer 0 (`PASS`/`HOLD`/`FAIL`) gates Layer 1 multiplicatively (Part II). Tier 2 actions always need expert human sign-off. | `RustPDILGatekeeper.evaluate_gate`; ADR-004 |
| 7 | **W3C PROV-O provenance** | Every material decision emits `prov:Entity/Activity/Agent` + `wasGeneratedBy/used/wasDerivedFrom/wasAttributedTo` to an append-oriented, hash-chained JSONL ledger. | `AuditSinkPort`; `schemas/provenance.schema.json`; `docs/PROVENANCE.md` |
| 8 | **P0 security & evaluator isolation** | No `pickle.load()`, `eval()`, `exec()`, user-controlled dynamic imports, unvalidated paths (`is_relative_to` allowed roots), or runtime mutation of protected evaluators (`h_ver`, `AFOS-SNT-01`, `rules.jsonLogic`, golden fixtures, `schemas/calibration_registry.json`). | boundary test unsafe-call scan; Tier 2 review of protected assets |

Operational corollaries (Sprint 0):

* **Kill latch.** `.adam_halt` (or `ADAM_HALT_FILE`) halts every entrypoint with exit `2` before any work.
* **Lockfiles** (`uv.lock`, `rust/Cargo.lock`, `pnpm-lock.yaml`) are tooling-generated only; a missing or
  drifted lockfile is a Layer 0 `FAIL` at boot (Invariant 8 supply-chain integrity).
* **Canonical tree.** A missing canonical root or an unmapped legacy root is a Layer 0 `FAIL` at boot.

---

## PART II — LAYER 0 × LAYER 1 MULTIPLICATIVE GATE

\[
L_1 = 0.45 \cdot \text{AnalyticalAccuracy} + 0.35 \cdot \text{EpistemicGovernance} + 0.20 \cdot \text{Actionability},
\qquad \text{all inputs finite and in } [0,1]
\]

\[
G_0 = \begin{cases} 1 & \text{Layer 0} = \texttt{PASS} \\ 0 & \text{Layer 0} \in \{\texttt{HOLD}, \texttt{FAIL}\} \end{cases}
\qquad
C_{\text{eff}} = G_0 \times L_1
\]

The product is the point: no Layer 1 excellence can buy back a Layer 0 fault, and a non-finite or
out-of-range input is itself a Layer 0 `FAIL`.

| Condition | Action | Exit |
|:----------|:-------|:----:|
| Layer 0 `PASS` and \(C_{\text{eff}} \ge 0.85\) | Eligible for autonomous low/medium-impact actions | `0` |
| Layer 0 `PASS` and \(0.50 \le C_{\text{eff}} < 0.85\) | Human review | `2` |
| Layer 0 `HOLD` | Human review; no autonomous promotion | `2` |
| Layer 0 `FAIL` or \(C_{\text{eff}} < 0.50\) | Hard abort | `4` |

**Tier 2 actions ALWAYS require authenticated expert human sign-off:** merging into `main`, editing
protected financial rules, credit/rating/capital actions, external publication, and changes to
constitutional security controls. Human approval is necessary but **cannot override a Layer 0 `FAIL`**.

Consensus (ADR-004): agent weight \(w_i = L0_i \cdot \text{evidence\_ratio}_i \cdot S_i^{\text{hist}} \cdot
\mathbb{I}(\neg\text{bottleneck\_critical}_i)\). `AFOS-SNT-01` and `AFOS-CMP-01` hold asymmetric veto.

---

## PART III — RETAINED v30.1 ARTICLES

## 1. Core Principles & Architectural Mandates

### Article I: Environmental Bifurcation (Core vs. Lab)

The repository enforces a strict, physical separation between fiduciary execution and experimental discovery. Cross-contamination is a critical failure.

* **Path A: The Core** (`core/agents/`, `core/credit_sentinel/`)
* **Mandate:** Deterministic execution, zero hallucination, Tier 1 G-SIB reliability.
* **Scope:** Underwriting, capital sizing, covenant compliance, and portfolio surveillance.
* **Invariants:** Strict Pydantic type safety, mandatory `try/except` wrappers around all external boundary crossings, zero unhandled exceptions, and immutable W3C PROV-O audit trails.


* **Path B: The Lab** (`experimental/`, `research/`, `tinker_lab/`)
* **Mandate:** Rapid discovery, maximal token throughput, swarm optimization.
* **Scope:** Novel agentic topologies, synthetic financial stress testing, and exploratory workflows.
* **Invariants:** Code resident in Path B must **never** be imported into Path A. Boundary violations trigger immediate and automated PR rejection.



### Article II: Decoupled Hybrid Cognitive Engine

Adam v30.1 rejects monolithic synchronous loops in favor of a structurally bifurcated cognitive model:

* **System 1 (The Neural Swarm - Autonomic Nervous System)**
* *Architecture:* Asynchronous, event-driven Pub/Sub (`AsyncAgentBase`).
* *Behavior:* Non-blocking I/O, sub-second latency, stateless execution driven by local data pheromones.
* *Function:* Continuous surveillance of SEC EDGAR feeds, real-time market data ingestion, and detection of deal premium volatility skews.


* **System 2 (The Neuro-Symbolic Graph - Prefrontal Cortex)**
* *Architecture:* Stateful Directed Acyclic Graphs (DAGs) orchestrating Temporal workflows.
* *Behavior:* Tool-augmented (MCP), deterministic, state-preserving, and fault-tolerant.
* *Function:* Multi-scenario cash flow modeling, Enterprise Value (EV) abstraction, covenant headroom calculation, and credit rating synthesis.



### Article III: Stateless Governance & Zero Hardcoded Logic

To prevent system decay and ensure auditability, business logic is entirely decoupled from execution code.

* All credit thresholds, regulatory boundaries, and covenant tests are evaluated via stateless **jsonLogic** engines (`adam_os/contexts/governance/engine.py`).
* Business rules, financial ratios, or underwriting criteria must **never** be embedded as conditional branching (`if/else`) inside Python execution modules.
* All constants, discount factors, and risk weights must reside in version-controlled YAML/JSON configuration manifests.

---

## 2. Autonomous Confidence Tiers & Decision Rubric

Every agent decision must emit an explicit confidence metric ($C \in [0.0, 1.0]$) alongside its reasoning lineage. System routing proceeds strictly according to the following thresholds:

| Operational Tier | Metric / Threshold | Action / Consequence |
| --- | --- | --- |
| **Autonomous Execution** | $C \ge 0.85$ | Pipeline completes for low/medium-impact actions. W3C PROV-O audit trail generated, cryptographically hashed, and committed to HDKG. |
| **Human-in-the-Loop (HITL)** | $0.50 \le C < 0.85$ | Pipeline execution halts safely. State is persisted in Temporal; task dispatch routes to the Nexus orchestrator for manual operator sign-off. |
| **Hard Rejection & Abort** | $C < 0.50$ | Absolute transaction abort. System issues a `CRITICAL_CONVICTION_BREACH` event, purges intermediate state, and commits diagnostics to telemetry. |
| **Bidirectional Divergence** | $\Vert\text{Model}_{\alpha} - \text{Model}_{\beta}\Vert > \theta$ | Triggers automated consensus arbitration. If unresolved after 2 cycles, immediately escalates to HITL review. |

---

## 3. Agent Role Boundaries & Contractual Invariants

### Core Arbitration & Underwriting Agents

#### Underwriting Agent (`AFOS-UWR-01`)

* **Authority:** Obligor credit risk assessment, cash flow forecasting, capital structure decomposition.
* **Mandatory Constraints:** Must calculate dual obligor-level Probability of Default (Model Alpha vs. Model Beta) to support neutrality arbitration.
* **Strict Prohibition:** Must *not* calculate bespoke facility-level PD. Facility PD is structurally derived strictly from obligor ratings and Loss Given Default (LGD) adjustments.

#### Compliance Agent (`AFOS-CMP-01`)

* **Authority:** Regulatory capital allocation, leverage lending guidelines, audit trail validation.
* **Mandatory Constraints:** Must evaluate bidirectional divergence against threshold $\theta$. Must definitively verify downside risk spreads prior to any capital buffer assignment.

#### Sentinel Agent (`AFOS-SNT-01`)

* **Authority:** System security, threat modeling, provenance attestation.
* **Mandatory Constraints:** Must abort execution if any sub-agent payload lacks a valid `jsonLogic_version` header. Must terminate and alert upon detecting hallucinated corporate entities, unsourced metrics, or synthetic market data in Path A.

#### System Orchestrator (`Nexus`)

* **Authority:** Workflow runtime, parallel task dispatch, Temporal state management.
* **Mandatory Constraints:** Must manage memory via Just-In-Time (JIT) retrieval against Qdrant vector memory. Must strictly prevent context stuffing (global context windows must never exceed operational baseline token budgets).

### Ecosystem Support Personas

* **Surveillance Agent:** Tracks deal premium volatility skews; streams alerts to Temporal without blocking UI threads.
* **Lexica Agent:** Handles semantic parsing and indexing of trailing 12-month SEC EDGAR filings (10-K, 10-Q, 8-K) strictly mapped to the HDKG.
* **Data Verification Agent:** Deterministic cross-validation of financial statements against primary SEC filings via CIK matching.
* **Meta-Cognitive Agent:** Continuous graph analysis scanning for disconnected nodes, reasoning loops, and logic fallacies in ongoing workflows.

---

## 4. Communication & MCP Protocols

### Article IV: Inter-Agent Interaction Rules

1. **No Direct Instantiation:** Agents must never instantiate peer agents. All inter-agent tasks are dispatched via the Nexus Orchestrator using structured output metadata:
```json
"metadata": {
  "next_step": "invoke_surveillance", 
  "payload": {"target_entity": "ACME_CORP"}
}

```


2. **Model Context Protocol (MCP):** Agents must prioritize deterministic MCP tools (`mcp.json`) over generative reasoning for arithmetic, financial statement reconciliation, and covenant calculations.
3. **Type-Safe Schemas:** All messages crossing agent boundaries must validate against explicit Pydantic models to ensure invariant structural integrity:

```python
from pydantic import BaseModel, Field
from typing import Dict, Any, List

class AgentInput(BaseModel):
    query: str = Field(..., description="Target objective or inquiry.")
    context: Dict[str, Any] = Field(default_factory=dict, description="Shared state retrieved via JIT memory.")
    tools: List[str] = Field(default_factory=list, description="Permitted MCP tool identifiers.")

class AgentOutput(BaseModel):
    answer: str = Field(..., description="Deterministic synthesis or memorandum.")
    sources: List[str] = Field(default_factory=list, description="Traceable citations (EDGAR URLs, internal IDs).")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Conviction score determining autonomous routing.")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Routing and telemetry directives.")
    prov_o_audit_trail: List[Dict[str, Any]] = Field(default_factory=list, description="W3C provenance log.")

```

---

## 5. Data Integrity & W3C PROV-O Provenance

Every node and edge generated in the HyperDimensionalKnowledgeGraph (HDKG v30.1) must satisfy strict institutional audit standards:

* **Cryptographic Lineage:** Every analytical assertion, financial metric, and covenant evaluation must feature a SHA-256 lineage hash referencing the raw extraction slice, filing date, and the specific parsing agent ID.
* **Grounding Invariant:** Unreferenced assertions are treated as catastrophic hallucinations. Any node lacking a verified citation will cause an immediate pipeline failure under Sentinel inspection.
* **HDKG Output Conformance:** System 2 outputs must strictly conform to the `[http://adam-financial.ai/schemas/v30.1/hdkg.json](http://adam-financial.ai/schemas/v30.1/hdkg.json)` schema, preserving implied facility ratings while ruthlessly omitting redundant bespoke PD fields.

---

## 6. Agentic Oversight Framework (AOF) & Safety Circuit Breakers

The AOF maintains autonomous operating guardrails across all environments to prevent runaway execution or fiduciary breaches:

* **Recursion & Budget Breakers:** Any agent workflow exceeding $8$ iterative graph cycles or consuming $> 150,000$ tokens without reaching a consensus milestone is terminated automatically.
* **Capital & Commitment Limits:** Agents are strictly forbidden from committing capital, signing advisory notices, modifying ledger balances, or submitting binding regulatory reports without explicit multi-signature human approval (Nexus HITL override).
* **State Quarantine:** If an agent node produces an output below the $0.50$ confidence threshold, its intermediate artifacts are immediately quarantined to prevent the pollution of the Qdrant vector memory.

---

## 7. Contribution & CI/CD Gating Standards

To maintain Tier 1 G-SIB compliance, all pull requests must satisfy these automated gates before merge logic can execute:

1. **Dependency Management:** Strict use of `uv`. Lockfiles (`uv.lock`) must remain flawlessly synchronized. Pip, poetry, or conda additions are automatically rejected by the CI runner.
2. **Test Isolation & Mocking:** 100% of external model calls, SEC queries, and financial APIs in test suites must be deterministically mocked. Tests must pass locally in WSL2/Linux via:
```bash
uv run pytest tests/ -v --strict-markers

```


3. **Architecture Enforcement:** CI scripts will reject any code where:
* Path B (`experimental/`) modules are imported into Path A (`core/`).
* Business logic or credit underwriting thresholds are hardcoded in `.py` files instead of `.jsonLogic` specs.
* Pydantic validation is bypassed (`**kwargs` injection) or raw dictionaries are passed across agent boundaries.



---

## 8. Constitutional Amendment Protocol

Amendments to this Constitution are permitted but require structural friction:

1. A formal Architecture Decision Record (ADR) detailing operational necessity and risk analysis.
2. Dual maintainer sign-off on the ADR.
3. Synchronous schema updates applied in `config/agent_schema.yaml` and `config/agents.yaml`.
4. Zero regressions across the full Path A validation harness.

---

## SYSTEM AUDIT & OPERATOR REVIEW LOG

**STATUS:** APPEND-ONLY

**COMPLIANCE:** W3C PROV-O LINEAGE ENFORCED

**PROTOCOL:** ARCHITECT_INFINITE

```text
[ENTRY: 0001] - SYSTEM RATIFICATION & TOOLING INITIALIZATION
TIMESTAMP: 2026-09-13T12:55:43 EDT
LOCATION_NODE: New York, NY, United States
ENVIRONMENT: Adam OS v30.1.0 (Path A / Core)
MODEL/ENGINE: Gemini 3.1 Pro (Paid Tier / Web)
OPERATOR_OVERRIDE: TRUE (HITL Verified)

EVENT METADATA
Action Context: Operator reviewed append-only log initialization for additional surgical tooling, harnessed loops, autonomous agents, and local environments.
Target Artifact: CONSTITUTION.md (Adam OS v30.1 Baseline)
Execution Summary: Constitutional baseline formally ratified. Validated isolation constraints (Path A vs. Path B), Pydantic schema mandates, and standardized LaTeX mathematical thresholds (e.g., $C \ge 0.85$, $\Vert\text{Model}_{\alpha} - \text{Model}_{\beta}\Vert > \theta$).
Conviction Score: C = 1.0 (Manual Operator Sign-off)

PROV-O LINEAGE HASH
SHA256: 7a9b3f2e1d4c6a8b0f5e9d2c1a3b5f7e4d6c8a0b2f1e3d5c7a9b1f3e5d7c9a2b

```

```text
[ENTRY: 0002] - v30.next SPRINT 0 CONSTITUTIONAL PROPOSAL (PENDING RATIFICATION)
TIMESTAMP: 2026-11-29 EST
ENVIRONMENT: Adam OS v30.next (branch release/v30.next)
MODEL/ENGINE: Devin (Cognition AI) — proposing agent, not a ratifying authority
OPERATOR_OVERRIDE: FALSE (awaiting Tier 2 human sign-off on the release/v30.next -> main PR)

EVENT METADATA
Action Context: Added Part I (eight Layer 0 invariants) and Part II (Layer 0 x Layer 1 multiplicative gate) from docs/ADAM_V30_NEXT_GENESIS_CAPSULE.md §2; retained v30.1 articles as Part III.
Target Artifact: CONSTITUTION.md (Adam OS v30.next proposal)
Execution Summary: Proposal only. Becomes binding when a human maintainer approves and merges the Sprint 0 PR.
Conviction Score: N/A (Tier 2 — human decision required)

PROV-O LINEAGE HASH
SHA256: PENDING_HUMAN_SIGNOFF
```
