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
- `skills/adam-model-eval-router/SKILL.md` — Claude 5.6 shadow staging, fail-closed routing, and deployment-replay requirements.
- `skills/adam-harness-v3/SKILL.md` — Anthropic client constraints (`thinking=off` ban, Pydantic v2 post-validation), `h_ver` completeness check, and `h_ctx` sanitization.
- `skills/adam-factory-challenger/SKILL.md` — `cot_monitorability_v1` dual-pass Tier 2–3 challenger rubric and red-team probes.
- `skills/migrate-post-quantum/SKILL.md` — PQC/cryptography routing guard excluding Claude 5.6 primaries.
- `skills/math-proof-auditor/SKILL.md` — Pure math and number theory routing guard excluding Claude 5.6 primaries.
- `skills/credit-stress-view/SKILL.md` — BLTC credit stress table for briefs, calculated by `core/credit_sentinel/stress_engine.py`.

## Discovery by coding agents
Each `SKILL.md` folder is linked from `.agents/skills/` (Codex, Copilot, Cursor, Gemini CLI and others) and `.claude/skills/` (Claude Code). To add a skill:
1. Create `<folder>/SKILL.md` starting with `name` and `description`. The description should say when to use it.
2. Link the folder from both places: `ln -s ../../skills/<name> .agents/skills/<name>`, and the same for `.claude/skills/`.
3. Run `pytest tests/unit/test_skills_portable.py`.

The test fails if a prompt names a skill that is not here. Paths in a `SKILL.md` are relative to its own folder unless they start with `skills/`. On Windows, turn on Git's `core.symlinks` before cloning.

To try a change to a skill, edit it on a branch and compare its results with `main`. Merging the pull request is the promotion.
