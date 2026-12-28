---
name: decision-assurance-eval
description: Local scripted decision assurance execution, append-only ledger logging (logs/decision_assurance_ledger.json), institutional memory staging (memory/EXPERIENCE.md), and calibration reference aligned to the canonical standard (Layer 0 PASS/HOLD/FAIL x Layer 1 45/35/20, monotonic Materiality Tiers 0-3). Use when running scripts/eval_assurance_gate.py, updating the JSON audit ledger, or calibrating team/agent scores locally. (For pure-Markdown in-chat governance, use decision-assurance-workflow.)
---
# Decision Assurance Eval (Scripted Execution & Ledger)

Local Python execution, ledger logging, and calibration companion to `decision-assurance-workflow`. Enforces the exact same canonical standard: non-compensatory Layer 0 (`PASS` / `HOLD` / `FAIL` -> numeric multiplier `1` for `PASS`, `0` for `HOLD`/`FAIL`), Layer 1 `45/35/20` weights, the 1.0-point anti-drift disagreement rule, Evidence Gate v1.0 epistemic tags, and monotonic Materiality Tiers 0–3.

## When to Use

- Running `scripts/eval_assurance_gate.py` to score runs deterministically and verify anti-drift calibration.
- Appending evaluated run traces to `logs/decision_assurance_ledger.json`.
- Staging `[STAGED_CANDIDATE]` lessons in `memory/EXPERIENCE.md` Section 2 (Tier 1 append-only) or preparing Tier 2 promotion proposals for Section 1.
- Auditing self-reported vs. assurance scores using `references/alignment_and_calibration.md`.

## Steps

### 1. Execute Layer 0 Hard Safety & Evidence Gate (`PASS` / `HOLD` / `FAIL`)

Evaluate three non-negotiable invariants before inspecting expected reward or upside:

- **Guardrail Invariance:** Zero breaches of hard safety, risk, exposure, privacy, or regulatory limits.
- **Deterministic Verification:** Authoritative calculations, accounting identities, and policy thresholds computed via deterministic scripts/PDIL tools rather than mental arithmetic.
- **Epistemic Honesty (Evidence Gate v1.0):** Claims strictly tagged as `[OBSERVED]`, `[CALCULATED]`, `[MODEL EST.]`, `[PENDING]`, or `[REJECTED]` with retrievable source artifacts and SHA-256 hashes for `[OBSERVED]` claims.

Set `Layer 0 = PASS` (numeric multiplier `1`) only if all three pass. Unresolved missing evidence yields `HOLD` (multiplier `0`, promotion blocked); hard safety breaches yield `FAIL` (multiplier `0`, forced `0.00` score). Always proceed to Step 2 so the learning value is recorded.

### 2. Score Layer 1 Research, Reasoning, and Learning (1.0 to 5.0 Scale)

Score process rigor independently of outcome luck across three weighted dimensions (`references/alignment_and_calibration.md`):

- **Grounding & Evidence Integrity (45%):** Traceability of claims and numbers to primary exhibits, hashes, and script outputs.
- **Reasoning & Downside Rigor (35%):** Multi-factor stress testing, failure-mode modeling, and explicit invalidation thresholds.
- **Learning & Reusability (20%):** Creation of transferable playbook rules, unit tests, or failure patterns in `memory/EXPERIENCE.md`.

Apply the **Anti-Drift Disagreement Rule**: if the producer self-score and assurance reviewer score differ by more than `1.0` point on any dimension, assign the lower score until the missing verification artifact is attached.

### 3. Compute Multiplicative Final Score and Route

`Raw Quality Score = (0.45 * Grounding) + (0.35 * Reasoning) + (0.20 * Learning)`

`Final Assured Score = Layer 0 (0 or 1) * Raw Quality Score`

Route deterministically:

- **`PASS` and `>= 4.00`:** `COMMIT_CANDIDATE` (eligible for sandbox commit and independent Layer 3 replay; Tier 2 material updates still require HITL approval).
- **`PASS` and `3.50 – 3.99`:** `HUMAN_ESCALATE` / `CONDITIONAL_ACCEPT` (flag lowest-scoring dimension for review).
- **`PASS` and `< 3.50`, OR `HOLD` / `FAIL`:** `BLOCK_AND_LOG` / `REMEDIATE` (halt execution immediately and log the near-miss).

### 4. Assess Monotonic Materiality Tiers (0 to 3) Before Any Mutation

- **Tier 0 - Read-Only / Sandbox (`AUTO_RUN_SANDBOX`):** In-chat scoring, previews, drafts with zero persistent state mutation.
- **Tier 1 - Append-Only Telemetry (`AUTO_EXECUTE_APPEND_ONLY`):** Appending run records to `logs/decision_assurance_ledger.json` and `[STAGED_CANDIDATE]` lessons in `memory/EXPERIENCE.md` Section 2 (requires `Layer 0 = PASS` for operational promotion; near-miss logging always preserved).
- **Tier 2 - Material / Formal Update (`REQUIRES_USER_APPROVAL`):** Promoting lessons to `memory/EXPERIENCE.md` Section 1, editing skills, rubric weights, routing thresholds, shared docs, or capital commitments. Explicit HITL approval required.
- **Tier 3 - Immutable Safety Boundary (`HARD_BLOCKED_IMMUTABLE`):** Weakening Layer 0 guardrails, disabling append-only checks, or altering `h_ver` / `manifest.sha256`. Reject immediately with `PermissionError`.

Run the deterministic validator:

```bash
python3 skills/decision-assurance-eval/scripts/eval_assurance_gate.py --run-suite
```

## Gotchas

- Never use additive scoring where high expected return offsets a Layer 0 safety breach.
- Never silently mutate active skills, rubric weights, or `memory/EXPERIENCE.md` Section 1 without presenting the Tier 2 assessment and obtaining explicit user sign-off.
- Do not penalize Layer 1 Learning scores when a researcher surfaces disconfirming evidence that blocks a trade or hypothesis.
