# ADAM Governed Agent Skills Registry

This directory contains deterministic, governed agent skills operating within the ADAM neuro-symbolic framework.

## Registered Skills

### 1. Epistemic State & Grounding Validator (`skills/epistemic_grounding.py`)
- **Manifest**: `schemas/agent_skill_manifest.json` (skill_id: `epistemic_grounding`)
- **Input Schema**: `schemas/epistemic_grounding_input.json`
- **Output Schema**: `schemas/epistemic_grounding_output.json`
- **Purpose**: Verifies agent assertions against actual repository artifacts and commits. Computes `promotion_allowed` deterministically via policy rather than model selection.

### 2. Quantitative Risk Engine Interoperability (`skills/pd_model_challenger.py`)
- **Manifest**: `schemas/pd_model_challenger_manifest.json` (skill_id: `pd_model_challenger`)
- **Input Schema**: `schemas/pd_model_challenger_input.json`
- **Output Schema**: `schemas/pd_model_challenger_output.json`
- **Purpose**: Calculates $EL = PD \times LGD \times EAD$ for credit proposals using fractional units ($0 \le PD \le 1$), compares challenger vs incumbent under specified tolerance thresholds, and emits non-authoritative proposals.

### 3. LLM-as-Judge & Arbiter (`skills/llm_as_judge_arbiter.py`)
- **Manifest**: `schemas/llm_as_judge_arbiter_manifest.json` (skill_id: `llm_as_judge_arbiter`)
- **Input Schema**: `schemas/llm_as_judge_arbiter_input.json`
- **Output Schema**: `schemas/llm_as_judge_arbiter_output.json`
- **Capabilities**: `multi_criteria_evaluation`, `pairwise_adversarial_adjudication`, `neuro_symbolic_tripwire_gating`, `human_alignment_calibration`
- **Purpose**: Performs multi-criteria scoring rubrics across empirical groundedness, reasoning rigor & downside completeness, and policy compliance (SR 11-7, SNC classifications, liquidity runway limits); head-to-head pairwise debate adjudication with position & verbosity bias mitigation and token density tracking; neuro-symbolic boolean tripwire gating (e.g., DSCR < 1.05x, unauthorized covenant add-backs, liquidity runway breach); and human alignment calibration computing Cohen's Kappa ($\kappa$) and Brier scores against Investment and Credit Committee outcomes.

### 4. Librarian & Archivist (`skills/librarian_archivist.py`)
- **Manifest**: `schemas/librarian_archivist_manifest.json` (skill_id: `librarian_archivist`)
- **Input Schema**: `schemas/librarian_archivist_input.json`
- **Output Schema**: `schemas/librarian_archivist_output.json`
- **Capabilities**: `unified_asset_ontology`, `bitemporal_lineage_replay`, `cross_entity_dependency_mapping`, `tiered_archival_lifecycle`
- **Purpose**: Maintains a strongly typed catalog connecting 5 primary institutional domains (Credit Facilities, Quantitative Models, Software Repositories, Project Backlogs, Research Intelligence) with bitemporal lineage (`valid_at`, `transaction_at`), SHA-256 fingerprinting, PROV-O metadata, cross-entity dependency mapping with critical path extraction, point-in-time replay, and tiered archival lifecycle management (`hot_memory` -> `warm_searchable` -> `cold_audit_storage`) with automated cache invalidation signals.

## Governance & Authority Invariants
- Skills run with `authority_level: proposal_only`. No skill can directly grant canonical state admission or approve credit decisions.
- Inputs and outputs are validated against JSON Schemas before and after process execution.
- All executions generate traceable provenance records and idempotency hashes.

## Governed Skill Specifications (`SKILL.md`)

| Skill | Canonical Spec | Bound Prompts | Description |
|---|---|---|---|
| `10q-liquidity-parser` | `skills/10q-liquidity-parser/SKILL.md` | 1 | Extracts FHLB reliance and CRE NPL logic from 10-Q filings. Use when a regional bank breaches the 0.85x PTBV threshold to isolate structural distress and eliminate False Discovery Rate (FDR) noise. |
| `adam-factory-challenger` | `skills/adam-factory-challenger/SKILL.md` | 0 | Adversarial dual-pass verification of ADAM Tier 2-3 artifacts (grounding, schema validity, reasoning monitorability). Use when red-teaming Tier 2-3 outputs before human sign-off. |
| `adam-financial-os` | `skills/adam-financial-os/SKILL.md` | 3 | Core AFOS v30.1 architecture, Path A/B firewall, System 1/2 routing, jsonLogic PDIL, and W3C PROV-O governance. Use when writing/refactoring ADAM agents, hooks, or safety gates. |
| `adam-harness-v3` | `skills/adam-harness-v3/SKILL.md` | 2 | ADAM v30.next harness engineering: Propose-Probe-Compose, lifecycle hooks, Layer 0 x Layer 1 gating, and SR 11-7 controls. Use when evolving harnesses, trace-replay, or shadow tests. |
| `adam-model-eval-router` | `skills/adam-model-eval-router/SKILL.md` | 0 | Gates for evaluating, routing and promoting models in ADAM. Use when adding a model to the registry, running model regression gates or changing routing. |
| `adam-repo-port-integrator` | `skills/adam-repo-port-integrator/SKILL.md` | 1 | Minimal-additive repo scanning, AST security gating, and orthogonal port integration (ADAM-PORT-CORE). Use when auditing external repos or integrating Rust/PyO3, PDIL, or CBF ports. |
| `adam-sre-ops-advisor` | `skills/adam-sre-ops-advisor/SKILL.md` | 1 | SRE & reliability advisor for adamvangrover/adam (PyO3 FFI, Pydantic v2, >50-agent DAGs, SR 11-7). Use when diagnosing tail latency, DAG bottlenecks, or ADAM runtime incidents. |
| `cache-search-recall` | `skills/cache-search-recall/SKILL.md` | 2 | Cognitive caching, bitemporal invalidation, and semantic/lexical retrieval routing. Use when designing or querying context fabrics, hierarchical RAG, or vector/relational memory. |
| `cbf-swarm-shadow-tester` | `skills/cbf-swarm-shadow-tester/SKILL.md` | 1 | Lexicographic Control Barrier Function (CBF) and adversarial swarm shadow-testing harness. Use when comparing CBF deflection against baseline agents under adversarial stress. |
| `credit-risk-briefing` | `skills/credit-risk-briefing/SKILL.md` | 6 | Institutional leveraged finance, BSL, and private credit risk briefings, covenant triage, and LMT/APR waterfalls. Use when updating credit models, running pre-IC audits, or EDGAR triage. |
| `credit-stress-view` | `skills/credit-stress-view/SKILL.md` | 0 | Shows how SOFR and HY spread moves shift an obligor's first-lien rate, coverage, cash flow, and recovery. Use when a brief covers BLTC or asks to rerun its capital-structure stress. |
| `decision-assurance-eval` | `skills/decision-assurance-eval/SKILL.md` | 2 | Local scripted decision assurance (Layer 0 x Layer 1 45/35/20) and sandbox audit ledger. Use when running eval_assurance_gate.py locally. (For in-chat governance, use decision-assurance-workflow.) |
| `decision-assurance-workflow` | `skills/decision-assurance-workflow/SKILL.md` | 1 | Pure-Markdown decision assurance governance: Layer 0 PASS/HOLD/FAIL, Layer 1 45/35/20, anti-drift rule, and Tiers 0-3. Use when scoring agent runs in chat. (For scripted runs, use decision-assurance-eval.) |
| `desk-and-risk-forensics` | `skills/desk-and-risk-forensics/SKILL.md` | 3 | Read-only trading execution forensics, TCA markout analysis, dealer quote parsing, and middle-office risk commentary. Use when diagnosing anomalous fills, P&L breaks, or risk-limit breaches. |
| `factory-autoresearch` | `skills/factory-autoresearch/SKILL.md` | 1 | Autonomous optimization loop for measurable engineering/ML metrics on isolated git branches with JSONL logging and keep/revert gating. Use when benchmarking or iterating on performance. |
| `factory-frontend-ts-craft` | `skills/factory-frontend-ts-craft/SKILL.md` | 1 | TypeScript, React, and frontend design craft: strict typing (no `as` casts), `useEffect` removal, `knip` triage, and polished web UI. Use when writing or reviewing TS/React/HTML interfaces. |
| `factory-human-writing` | `skills/factory-human-writing/SKILL.md` | 1 | Rewrites or drafts prose to sound crisp, direct, and human by stripping AI filler, inflated adjectives, and formulaic rhythms. Use when humanizing emails, memos, newsletters, or docs. |
| `factory-security-engineer` | `skills/factory-security-engineer/SKILL.md` | 1 | STRIDE threat modeling, commit/PR security scanning (OWASP Top 10 & LLM Top 10), exploitability filtering, and CWE patch drafting. Use when running security audits or reviewing PR diffs. |
| `graph-credit-contagion` | `skills/graph-credit-contagion/SKILL.md` | 2 | Corporate hierarchy mapping, LMT priming trees, Catala/Z3 covenant default-logic verification, and GNN credit contagion modeling. Use for parent-sub debt stacks, IP dropdowns, or uptier cascades. |
| `headline-arena-hitl` | `data/headline_arena/SKILL.md` | 0 | Human-in-the-loop forecasting loop for Headline Arena (stage, review, dispatch, settle, learn). Use when staging predictions, auditing settlements, or tuning ADAM-Macro-Sentinel priors. |
| `hunt-and-kill-arbitrage` | `skills/hunt-and-kill-arbitrage/SKILL.md` | 3 | Institutional arbitrage, predatory execution, and counter-swarm defense analysis (HITL-gated, Module 8). Use for forced-seller dislocations, cash-vs-CDS basis, LMT traps, or dispersion trades. |
| `librarian-archivist` | `skills/librarian-archivist/SKILL.md` | 1 | Institutional asset, model, and project lifecycle archivist with bitemporal catalogs, W3C PROV-O, SHA-256 hashes, and dependency graphs. Use when indexing or archiving ADAM artifacts. |
| `llm-as-judge-arbiter` | `skills/llm-as-judge-arbiter/SKILL.md` | 1 | Rubric-based evaluation, adversarial debate adjudication, and Layer 0 tripwire arbitration for credit, macro, and code outputs. Use when judging memos, patches, or underwriter/challenger debates. |
| `market-mayhem` | `market-mayhem/SKILL.md` | 0 | Produces institutional macroeconomic, cross-asset, and credit market intelligence briefings and structured JSON. Use for macro outlooks, CIO/IC memos, scenario analysis, and positioning. |
| `market-mayhem-newsletter` | `skills/market-mayhem-newsletter/SKILL.md` | 2 | Global macro newsletter, cross-asset signal matrix, BLTC stress/Vasicek tail PD, 75/25 Barbell playbooks, and PROV-O telemetry. Use when drafting Market Mayhem briefs or resolving brief conflicts. |
| `math-proof-auditor` | `skills/math-proof-auditor/SKILL.md` | 0 | Audits formal mathematics, number theory and symbolic proofs, and says which models may do it. Use when checking a proof or routing a proof task. |
| `migrate-post-quantum` | `skills/migrate-post-quantum/SKILL.md` | 1 | Post-quantum cryptography migration and NIST FIPS 203/204/205 compliance audits. Use when replacing or auditing cryptography for quantum resistance, or routing such a task. |
| `ops-nav-lpa-reconciliation` | `skills/ops-nav-lpa-reconciliation/SKILL.md` | 4 | Middle-office fund operations, shadow NAV tie-out, LPA fee/carry waterfalls, and SEC Marketing Rule checks. Use for position/cash breaks, month-end close, or DDQ/investor-letter reviews. |
| `pd-backtesting-calibration` | `skills/pd-backtesting-calibration/SKILL.md` | 2 | Out-of-time PD backtesting, discriminatory power (ROC-AUC, Gini, KS), goodness-of-fit (Brier, CRPS), and migration audits. Use when validating PD models or setting 2LoD override floors. |
| `perimeter-posture-auditor` | `skills/perimeter-posture-auditor/SKILL.md` | 1 | Fail-closed security posture audits across Google Workspace, GitHub (Dependabot, CodeQL, CI), and local snapshots. Use for security sweeps, Workspace audits, or CI/dependency triage. |
| `quant-signal-and-replication` | `skills/quant-signal-and-replication/SKILL.md` | 2 | Quantitative research, academic paper replication, point-in-time feature engineering, and out-of-sample signal testing. Use for survivorship-free backtests or multiple-testing controls. |
| `skill-lifecycle-manager` | `skills/skill-lifecycle-manager/SKILL.md` | 1 | Portfolio governance for auditing, A/B testing, upgrading, consolidating, and retiring agent skills. Use when checking skill overlap, trigger collisions, capability gaps, or deprecations. |
| `sre-ops-advisor` | `skills/sre-ops-advisor/SKILL.md` | 1 | General-purpose SRE advisor for non-ADAM services: log analysis, p50/p95/p99 latency, traces, and remediations. Do NOT use for adamvangrover/adam (use adam-sre-ops-advisor instead). |
| `world-modeling` | `skills/world-modeling/SKILL.md` | 2 | Multi-factor global macro world modeling, state vectors, cross-asset transmission, and regime-shift classification. Use when modeling macro transitions, liquidity plumbing, or yield-curve loops. |

## Discovery by coding agents
Each `SKILL.md` folder is linked from `.agents/skills/` (Codex, Copilot, Cursor, Gemini CLI and others), `.claude/skills/` (Claude Code), and `.devin/skills/` (Devin), and published as a read-only machine index at `/adam/api/skills_index.json` (and `/adam/catalog/`). To add a skill:
1. Create `skills/<name>/SKILL.md` with YAML frontmatter `name` and a concise `description` (<=220 chars, trigger-focused for progressive disclosure).
2. Link the folder from all three discovery roots: `ln -s ../../skills/<name> .agents/skills/<name>`, and the same for `.claude/skills/` and `.devin/skills/`.
3. Run `pytest tests/unit/test_skills_portable.py tests/unit/test_readonly_endpoints.py`.

The test fails if a prompt names a missing skill, a client link is missing, or descriptions exceed the boot-context budget (<=220 chars/skill, <=8,000 chars total). Paths in a `SKILL.md` are relative to its own folder unless they start with `skills/`. On Windows, turn on Git's `core.symlinks` before cloning.

To try a change to a skill, edit it on a branch and compare its results with `main`. Merging the pull request is the promotion.
