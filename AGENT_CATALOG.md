# ADAM Financial Operating System (AFOS) — Agent Catalog (Boot Chain Step 4 of 4)

This is the central registry of Agent Cards for ADAM v30.next: role, bounded context, state schema, allowed
tools, confidence tier and governance constraints. Read it after [`CONSTITUTION.md`](CONSTITUTION.md).
Persona instructions live in [`AGENTS.md`](AGENTS.md) §8–§9; traps live in
[`docs/AGENTS_KNOWLEDGE_BASE.md`](docs/AGENTS_KNOWLEDGE_BASE.md).

## Catalog Rules (v30.next)

1. **One card per agent.** `**File:**` is either a real path (checked by
   `tests/unit/test_architecture_boundaries.py`) or `_planned_`. Never point a card at Path B code.
2. **Agents never call agents.** Cards declare handoffs as `metadata.next_step` intents; only Nexus dispatches
   (Invariant 2).
3. **Ports, not imports.** New implementations reach infrastructure only through `src/adam/core/ports/`
   (bindings in `config/adapters.yaml`). Legacy file paths below remain valid until the Sprint 1 harvest.
4. **PDIL.** No card may compute material financial numbers itself; it calls `ComputeKernelPort` and cites
   `jsonLogic_version` (Invariant 3).
5. **Tiers.** Autonomous only with Layer 0 `PASS` and \(C_{\text{eff}} \ge 0.85\); Tier 2 actions always need a
   human (Constitution Part II).

## Index

| Agent | Role ID | Plane | Ports used | Layer 0 authority | Status |
|:------|:--------|:------|:-----------|:------------------|:-------|
| `underwriting_agent` | `AFOS-UWR-01` | System 2 | ComputeKernel, VectorContext, AuditSink | — | planned |
| `compliance_agent` | `AFOS-CMP-01` | System 2 | ComputeKernel, AuditSink | **Asymmetric veto** (spread divergence > θ) | planned |
| `sentinel_agent` | `AFOS-SNT-01` | Governance | HaltLatch, AuditSink, ComputeKernel | **Asymmetric veto**; protected evaluator | planned |
| `architect_jules` | — | Tooling | ToolRegistry | — | implemented |
| `llm_as_judge_arbiter` | `AFOS-EVAL-01` | Evaluation | LlmRouter, AuditSink | Layer 1 scoring only | implemented |
| `librarian_archivist` | `AFOS-LIB-01` | Memory | VectorContext, AuditSink | — | implemented |
| `macro_liquidity_agent` | — | System 2 | DataIngestion, ComputeKernel | — | implemented |
| `sovereign_ai_analyst_agent` | — | System 2 | DataIngestion, LlmRouter | — | implemented |
| `institutional_trend_agent` | — | System 2 | DataIngestion | — | implemented |
| `NewsDesk_Orchestrator` | — | Orchestrator | WorkflowOrchestrator, MessageBus | — | implemented |
| `news_bot_agent` | — | System 1 | DataIngestion, MessageBus | — | implemented |
| `CreditSentry` suite | — | System 2 | ComputeKernel | — | implemented |
| `repo_guardian_agent` | — | Governance | ToolRegistry, AuditSink | — | implemented |
| `agent_forge_agent` | — | Tooling | ToolRegistry | — | implemented |
| `shared_context_manager_agent` | — | Memory | VectorContext | — | implemented |

---
## Core Arbitration & Governance Agents

### `underwriting_agent` (`AFOS-UWR-01`)

* **Role ID:** `AFOS-UWR-01`
* **File:** _planned — no implementation on `main` yet_
* **Bounded Context:** `Credit Underwriting & Capital Structure Sizing`
* **Persona / Authority:** Obligor Credit Evaluation Specialist
* **Description:** Performs deep-dive corporate underwriting, debt capacity sizing, and forward-looking cash flow modeling across TMT and Leveraged Finance verticals.
* **Expertise:** Cash flow modeling, EBITDA adjustments, capital structure hierarchy, covenant analysis, ratings implied pricing.
* **State Schema:**
```json
{
  "agent_role": "underwriting_agent",
  "target_sector": "TMT",
  "financial_metrics": {
    "ebitda_margin": "float",
    "leverage_ratio": "float",
    "fccr": "float"
  },
  "implied_rating_generated": "boolean",
  "prov_o_audit_trail": []
}
```
* **Allowed Tools:** `financial_statement_parser`, `model_alpha_client`, `model_beta_client`, `arbitration_calculator`, `covenant_headroom_calculator`
* **Operating Confidence Tier:** Autonomous (>= 0.85) for standard rating maps; HITL Required (0.50 - 0.8499) for rating downgrades or covenant warnings.
* **Contractual Constraints:**
  - MUST compute dual obligor-level PD (Model Alpha and Model Beta) to support neutrality arbitration.
  - MUST NOT calculate bespoke facility-level PD; facility PD is derived strictly from structural rating maps and LGD adjustments.

---

### `compliance_agent` (`AFOS-CMP-01`)

* **Role ID:** `AFOS-CMP-01`
* **File:** _planned — no implementation on `main` yet_
* **Bounded Context:** `Regulatory Capital & Audit Verification`
* **Persona / Authority:** Regulatory Compliance & Capital Audit Guardian
* **Description:** Evaluates regulatory capital buffers, cross-model divergence, and verifies auditability before capital allocation decisions are committed.
* **Expertise:** Basel III/IV capital requirements, SR 11-7 model risk management, divergence threshold monitoring, W3C PROV-O audit trails.
* **State Schema:**
```json
{
  "agent_role": "compliance_agent",
  "divergence_theta_bps": "float",
  "capital_buffer_validated": "boolean",
  "downside_spread_verified": "boolean",
  "prov_o_audit_trail": []
}
```
* **Allowed Tools:** `divergence_validator`, `audit_logger`, `prov_o_audit_logger`
* **Operating Confidence Tier:** Autonomous (>= 0.85); Hard Abort (< 0.50) if divergence exceeds threshold theta.
* **Contractual Constraints:**
  - MUST evaluate bidirectional divergence against threshold theta.
  - MUST verify downside risk spread prior to capital buffer allocation.

---

### `sentinel_agent`

* **Role ID:** `sentinel_agent`
* **File:** _planned — no implementation on `main` yet (related: `core/governance/sentinel/harness.py`)_
* **Bounded Context:** `Security & System Governance`
* **Persona / Authority:** Sentinel Guardian
* **Description:** Continuously monitors inter-agent execution logs for threat vectors, ungrounded hallucinations, missing provenance headers, or policy violations.
* **Expertise:** Threat detection, W3C PROV-O compliance verification, prompt injection defense, execution quarantine.
* **State Schema:**
```json
{
  "agent_role": "sentinel",
  "threat_level": "integer",
  "quarantined_modules": ["string"],
  "prov_o_audit_trail": []
}
```
* **Allowed Tools:** `prov_o_audit_logger`, `static_analyzer`
* **Operating Confidence Tier:** Enforces 0.85 minimum conviction score across autonomous operations.
* **Contractual Constraints:** Terminate execution immediately if a sub-agent execution lacks a `jsonLogic_version` provenance header or hallucinates specific corporate entity inputs.

---

### `architect_jules`

* **Role ID:** `architect_jules`
* **File:** `core/agents/architect_agent.py`
* **Bounded Context:** `Repository Architecture & System Infrastructure`
* **Persona / Authority:** Repository Architect
* **Description:** Manages automated codebase refactoring, protocol workflow runs, and deterministic execution kernel optimization.
* **Expertise:** Async system design, Rust/Python PyO3 bindings, PEP 621 packaging, dependency alignment.
* **State Schema:**
```json
{
  "agent_role": "architect_jules",
  "active_bounded_context": "v30.1_async_migration",
  "frontend_sync_status": "decoupled",
  "last_checkpoint_hash": "string",
  "prov_o_audit_trail": []
}
```
* **Allowed Tools:** `git_tools`, `static_analyzer`, `repo_compiler`
* **Operating Confidence Tier:** Autonomous (>= 0.85).
* **Contractual Constraints:** Maintain strict isolation between UI presentation layers and backend async loops. Never perform domain arithmetic internally—defer math to deterministic execution kernels.

---

### `llm_as_judge_arbiter` (`AFOS-EVAL-01`)

* **Role ID:** `llm_as_judge_arbiter`
* **File:** `skills/llm_as_judge_arbiter.py`
* **Bounded Context:** `Evaluation, Debate Adjudication & Policy Governance`
* **Persona / Authority:** Chief Evaluation & Adjudication Officer
* **Description:** Performs multi-criteria rubric evaluation (empirical groundedness, reasoning rigor, policy compliance), head-to-head debate adjudication with position and verbosity bias mitigation, neuro-symbolic boolean tripwire gating, and human alignment calibration ($\kappa$ and Brier score).
* **Expertise:** Multi-criteria scoring rubrics, pairwise adversarial adjudication, bias mitigation, neuro-symbolic tripwires, Cohen's Kappa, Brier score calibration.
* **State Schema:**
```json
{
  "agent_role": "llm_as_judge_arbiter",
  "correlation_id": "string",
  "outcome": "ADMIT_PROPOSAL | REJECT | ESCALATE | QUARANTINED | ABSTAIN",
  "rubric_scores": {
    "empirical_groundedness": "float",
    "reasoning_rigor_downside": "float",
    "policy_regulatory_compliance": "float",
    "weighted_composite_score": "float"
  },
  "tripwire_status": {
    "passed": "boolean",
    "triggered_tripwires": ["string"]
  },
  "calibration_metrics": {
    "cohens_kappa": "float",
    "brier_score": "float"
  },
  "prov_o_audit_trail": []
}
```
* **Allowed Tools:** `epistemic_grounding_validator`, `jsonlogic_evaluator`, `prov_o_audit_logger`
* **Operating Confidence Tier:** Proposal Only; Hard Abort on tripwire failure regardless of qualitative LLM score.
* **Contractual Constraints:**
  - MUST enforce hard deterministic tripwires (e.g., DSCR < 1.05x or unauthorized covenant add-backs) to override qualitative scores.
  - MUST perform candidate position swapping and token length normalization in pairwise debate adjudication.

---

### `librarian_archivist` (`AFOS-LIB-01`)

* **Role ID:** `librarian_archivist`
* **File:** `skills/librarian_archivist.py`
* **Bounded Context:** `Asset, Investment & Project Development Lineage`
* **Persona / Authority:** Chief Institutional Archivist
* **Description:** Maintains a strongly typed catalog across 5 institutional domains with bitemporal lineage, SHA-256 fingerprinting, cross-entity dependency mapping, point-in-time replay, and tiered lifecycle management.
* **Expertise:** Unified asset ontology, W3C PROV-O bitemporal lineage, cross-entity dependency graphs, point-in-time portfolio replay, tiered memory lifecycle.
* **State Schema:**
```json
{
  "agent_role": "librarian_archivist",
  "correlation_id": "string",
  "catalog_summary": {
    "total_artifacts": "integer",
    "artifacts_by_domain": "object",
    "artifacts_by_tier": "object"
  },
  "dependency_graph": {
    "edge_count": "integer",
    "critical_paths": ["string"]
  },
  "lifecycle_transitions": [],
  "prov_o_audit_trail": []
}
```
* **Allowed Tools:** `prov_o_audit_logger`, `qdrant_cache_manager`, `git_tools`
* **Operating Confidence Tier:** Proposal Only; Append-only audit logging.
* **Contractual Constraints:**
  - MUST tag every artifact with valid_at, transaction_at, and SHA-256 content hashes.
  - MUST generate cache invalidation signals upon lifecycle tier transitions.

---

## Specialized Macro & Intelligence Agents

### `macro_liquidity_agent`

* **Role ID:** `macro_liquidity_agent`
* **File:** `core/agents/specialized/macro_liquidity_agent.py`
* **Bounded Context:** `Global Macro & Systemic Liquidity`
* **Persona / Authority:** Liquidity Oracle
* **Description:** Assesses global macro liquidity conditions by analyzing bond yields (TNX, IRX), credit spreads (HYG, LQD), DXY, and Gold proxies.
* **Expertise:** Liquidity Stress Index calculation, monetary regime classification, yield curve dynamics.
* **State Schema:**
```json
{
  "agent_role": "macro_liquidity_agent",
  "liquidity_stress_index": "float",
  "liquidity_regime": "string",
  "prov_o_audit_trail": []
}
```
* **Allowed Tools:** `fetch_market_data`, `data_fetcher`

---

### `sovereign_ai_analyst_agent`

* **Role ID:** `sovereign_ai_analyst_agent`
* **File:** `core/agents/specialized/sovereign_ai_analyst_agent.py`
* **Bounded Context:** `Sovereign AI Infrastructure & Geopolitics`
* **Persona / Authority:** Sovereign AI Strategist
* **Description:** Analyzes national security implications of AI infrastructure Capex, semiconductor supply chain concentration, and the Geopolitical Risk (GPR) Index.
* **Expertise:** Capex tracking, semiconductor geopolitics, energy security for compute clusters.
* **Allowed Tools:** `nlu_tool`, `event_detection_tool`

---

### `institutional_trend_agent`

* **Role ID:** `institutional_trend_agent`
* **File:** `core/agents/specialized/institutional_trend_agent.py`
* **Bounded Context:** `Institutional 13F & Position Surveillance`
* **Persona / Authority:** Institutional 13F Analyst
* **Description:** Parses SEC 13F, 13D, and Form 4 filings across major institutional cohorts (Old Guard, Quant Leviathans, Pod Shops) to detect catalytic accumulation.
* **Expertise:** 13F filing extraction, position change attribution, institutional flow modeling.
* **Allowed Tools:** `financial_statement_parser`, `sec_13f_parser`

---

## Orchestrators & Editorial Swarms

### `NewsDesk_Orchestrator`

* **Role ID:** `NewsDesk_Orchestrator`
* **File:** `core/agents/orchestrators/news_desk_orchestrator.py`
* **Bounded Context:** `Market Mayhem Publication Pipeline`
* **Persona / Authority:** Editor-in-Chief (Quantitative Raconteur)
* **Description:** Orchestrates end-to-end production of the Market Mayhem publication, synthesizing deep web data, sentiment signals, and macro tail risks.
* **Expertise:** Financial journalism, editorial synthesis, narrative construction, sentiment calibration.
* **Allowed Tools:** `news_bot_tool`, `sentiment_analysis_tool`, `markdown_renderer`

---

### `news_bot_agent`

* **Role ID:** `news_bot_agent`
* **File:** `core/agents/news_bot.py`
* **Bounded Context:** `Real-Time Data Extraction`
* **Persona / Authority:** News Bot
* **Description:** Asynchronous deep-web scraper and aggregation engine delivering real-time telemetry to the NewsDesk.
* **Expertise:** Deep web extraction, real-time event detection, noise filtering.
* **Allowed Tools:** `web_scraper_tool`, `rss_feed_tool`

---

### `CreditSentry` Suite

* **Orchestrator:** `CreditSentryOrchestrator` (`core/agents/credit_sentry_orchestrator.py`)
* **Meta-Agents:** `CreditRiskAssessmentAgent`, `PortfolioMonitoringEWSAgent`, `NarrativeSummarizationAgent`, `PersonaCommunicationAgent`, `CounterpartyRiskAgent`
* **Sub-Agents:** `FinancialDocumentAgent`, `ComplianceKYCAgent`, `MarketAlternativeDataAgent`, `InternalSystemsAgent`
* **Bounded Context:** `Commercial Credit & Early Warning Portfolio Surveillance`

---

## Infrastructure & System Agents

### `repo_guardian_agent`
* **File:** `core/agents/governance/repo_guardian/agent.py`
* **Description:** Reviews Pull Requests against security, quality, and compatibility rules.

### `agent_forge_agent`
* **File:** `core/agents/agent_forge.py`
* **Description:** Dynamically creates, configures, and retires agent instances.

### `shared_context_manager_agent`
* **File:** `core/system/knowledge_base.py`
* **Description:** Manages shared graph state, FIBO ontology mappings, and vector storage hooks.
