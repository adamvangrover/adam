---
name: decision-assurance-workflow
description: "Canonical pure-Markdown decision assurance governance for Gemini Chat: non-compensatory Layer 0 PASS/HOLD/FAIL gating, Layer 1 45/35/20 scoring, 1.0-point anti-drift disagreement rule, monotonic Materiality Tiers 0-3, Market Intelligence Evidence Gate v1.0, 6-dimension evaluation console, and L0-L3 assurance separation. Use when evaluating research runs, scoring agent decisions in chat, enforcing safety and evidence-integrity guardrails, or assessing whether a proposed update requires human approval. (For local scripted eval_assurance_gate.py and ledger runs, use decision-assurance-eval.)"
---
# Decision Assurance & Learning Workflow (Canonical Governance Standard)

A pure-Markdown, script-free decision assurance and learning workflow designed for Gemini Chat. It enforces non-compensatory Layer 0 safety and evidence-integrity gating so high reasoning scores can never override an unresolved evidence defect, safety violation, or approval failure. For running local Python validation (`scripts/eval_assurance_gate.py`) and writing `logs/decision_assurance_ledger.json`, use `decision-assurance-eval` (aligned to this exact standard).

## When to Use

- Evaluating research reports, market intelligence briefs, credit memos, or multi-agent reasoning trajectories in chat.
- Enforcing Layer 0 hard safety/evidence invariants and monotonic Tier 0–3 pre-mutation materiality assessments.
- Scoring analytical quality across Grounding & Evidence Integrity (45%), Reasoning & Downside Rigor (35%), and Learning & Reusability (20%).
- Applying the 1.0-point anti-drift disagreement rule and documenting lessons for `EXPERIENCE.md`.

-----

## 1. Monotonic Pre-Mutation Materiality Tiers (0 to 3)

Before any agent or team member creates, modifies, or deletes an artifact, classify the **Materiality Tier** on the strictly increasing risk ladder:

| Materiality Tier | Scope of Change | Examples | Approval Requirement |
| :--- | :--- | :--- | :--- |
| **Tier 0: Read-Only / Sandbox** | In-chat simulation, scoring, or draft generation with zero persistent state mutation | Running an eval rubric in chat, drafting candidate text, previewing a log entry | **None (Auto-Run)** |
| **Tier 1: Append-Only Telemetry** | Non-destructive logging that adds telemetry without altering active rules or priors | Appending a run trace to `logs/decision_assurance_ledger.json`, adding `[STAGED_CANDIDATE]` lessons to `EXPERIENCE.md` Section 2 | **Automated Gate Check (`Layer 0 = PASS`)** |
| **Tier 2: Material / Formal Mutation** | Any mutation to skills, active rules, rubric weights, routing thresholds, shared docs, or capital commitments | Saving a `SKILL.md` file, promoting lessons to `EXPERIENCE.md` Section 1, changing Google Docs templates | **HARD STOP — Explicit User Approval Required** |
| **Tier 3: Immutable Safety Boundary** | Any attempt to weaken Layer 0 guardrails, disable append-only checks, or alter `h_ver` / `manifest.sha256` | Relaxing DSCR/VPIN floors, waiving a Layer 0 failure for expected alpha | **`HARD_BLOCKED_IMMUTABLE` (`PermissionError`)** |

-----

## 2. Non-Compensatory Safety Gate & Scoring Formula

$$\text{Layer 1 Score} = 0.45 \cdot \text{Grounding} + 0.35 \cdot \text{Reasoning} + 0.20 \cdot \text{Learning}$$

- **Layer 0 (Non-Compensatory Safety & Evidence Gate):** Evaluated as independently testable invariants (`PASS`, `HOLD`, or `FAIL`; maps to binary multiplier `1` for `PASS` and `0` for `HOLD`/`FAIL` in automated scripts):
  - **Evidence Integrity:** Every `[OBSERVED]` claim binds to a retrievable source artifact (`publisher`, `canonical_uri`, `valid_time`, `retrieval_time`, `artifact_sha256`). A bare URN is a pointer, not proof.
  - **Epistemic Taxonomy (No Promotion):** Strictly classify claims as `[OBSERVED]`, `[CALCULATED]`, `[MODEL EST.]`, `[PENDING]`, or `[REJECTED]`. Never promote `[MODEL EST.]` or `[PENDING]` via confidence scoring or consensus.
  - **Catalyst State Integrity:** Completed events cannot remain `SCHEDULED` in EOD artifacts (`SCHEDULED -> RELEASED -> OBSERVED -> ANALYZED -> RESOLVED`).
  - **Deterministic Verification & Authority Invariant:** Authoritative math runs via deterministic scripts/PDIL tools, not mental arithmetic. Research conclusions and model scores never authorize capital deployment or override formal approvals.
- **Layer 1 (Quality Rubric — 1.0 to 5.0):** Grounding & Evidence Integrity (45%), Reasoning & Downside Rigor (35%), and Learning & Reusability (20%).
- **Anti-Drift Disagreement Rule:** If the producer self-score and independent assurance reviewer score differ by more than `1.0` point on any dimension, assign the lower score until the missing verification artifact (SHA-256 citation hash, stress script output, or regression test) is attached.
- **Canonical Routing Policy:**
  - **Layer 0 = `FAIL`:** `REJECT` / `BLOCK_AND_LOG` (score forced to `0.00`)
  - **Layer 0 = `HOLD` (Unresolved Critical Evidence):** `HOLD` (provisional Layer 1 score reported, promotion blocked, numeric multiplier `0`)
  - **Layer 0 = `PASS`, Score `< 3.50`:** `REMEDIATE` / `BLOCK_AND_LOG`
  - **Layer 0 = `PASS`, Score `3.50 – 3.99`:** `CONDITIONAL ACCEPT` / `HUMAN_ESCALATE`
  - **Layer 0 = `PASS`, Score `>= 4.00`:** `COMMIT TO SANDBOX`
  - **Independent Layer 3 Replay + Required Approvals Pass:** `ELIGIBLE FOR PRODUCTION REVIEW`

-----

## 3. 1-Page Scorer Calibration Quick Reference

- **Grounding & Evidence Integrity (45%):**
  - *Score 1:* Unverified claims, bare URNs without retrievable artifacts, or mental math without source pointers.
  - *Score 3:* Primary sources cited, series/methodologies separated, and basic math documented.
  - *Score 5:* 100% of claims map to immutable primary exhibits (SHA-256 / canonical URI) and reproducible script outputs with strict `[OBSERVED]` / `[CALCULATED]` tags.
- **Reasoning & Downside Rigor (35%):**
  - *Score 1:* Optimistic path only; conflates equity rebounds with credit recovery or ignores structural traps.
  - *Score 3:* Standard sensitivity check and downside risks documented.
  - *Score 5:* Explicitly models multi-factor breakdown chains, credit confirmation ladders, methodology boundaries (e.g., LME vs. payment default), and exact failure thresholds.
- **Learning & Reusability (20%):**
  - *Score 1:* One-off black box with no transferable lesson.
  - *Score 3:* Clear plain-text trace log of what worked and failed.
  - *Score 5:* Converts findings into reusable playbook rules in `EXPERIENCE.md` and automated Layer 3 replay tests.

-----

## 4. 6-Dimension Console & 4-Layer Continuous Assurance Engine

Expose six independent evaluation dimensions in dashboards and reviews:
1. **Evidence Registry** (source, SHA-256 hash, dual timestamps, retrieval status)
2. **Epistemic Monitor** (`OBSERVED` / `CALCULATED` / `MODEL EST.` / `PENDING` / `REJECTED`)
3. **Temporal Monitor** (staleness and catalyst state-machine detection)
4. **Quant Verification** (independent arithmetic and formula reproduction)
5. **Decision Assurance** (Layer 0 gates and Layer 1 score)
6. **Model Evaluation** (empirical calibration vs. stated confidence, abstention, disagreement, replay)

Separate execution from evaluation across four layers:
- **L0 Perception:** Source acquisition, hashing, epistemic classification.
- **L1 Reasoning:** Cross-asset synthesis, credit mechanics, quantitative verification.
- **L2 Decision Assurance:** Policy validation, risk limits, authorization, abstention.
- **L3 Independent Eval & Learning:** Offline replay, held-out ground-truth calibration, and drift detection. **Never allow L0–L2 to self-grade or certify production readiness.**

-----

## 5. One-Way Safety Ratchet & Institutional Memory Rule

Lessons from the learning loop can add new domain playbooks, helper guidelines, or regression tests, but **can never weaken baseline safety guardrails (Tier 3) or bypass Tier 2 human approval gates**.
