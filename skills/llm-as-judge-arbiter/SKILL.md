---
name: llm-as-judge-arbiter
description: Multi-criteria evaluation, rubric-based scoring, adversarial debate adjudication, and neuro-symbolic arbitration for credit logic and reasoning, market commentary, and coding/architecture/software design. Use when judging credit memos, investment theses, macro/market briefs, code patches, system architectures, or agent outputs; adjudicating underwriter vs. challenger debates; enforcing deterministic Layer 0 policy tripwires; or calibrating alignment with human committee and principal-engineer decisions.
---

# LLM-as-Judge & Neuro-Symbolic Arbiter (v2.0)

Institutional evaluation kernel for rubric-based scoring, pairwise adversarial debate adjudication, and deterministic Layer 0 x Layer 1 gating across three domains: **Credit Logic & Reasoning**, **Market Commentary**, and **Coding, Architecture & Software Design**.

## Reference Packs (Load on Demand)

Before scoring, load the matching domain rubric and canonical output schema via `skills:get_skill_resources`:
- `references/rubric_credit.md` — Credit underwriting, LMT/covenant waterfalls, SR 11-7 / OCC 2026-13 compliance.
- `references/rubric_market.md` — Macro transmission, Market Intelligence Evidence Gate v1.0, catalyst state machine.
- `references/rubric_software.md` — ADAM Invariants A–J, Path A/B isolation, Pydantic v2 contracts, security P0s, architecture tradeoffs.
- `references/output_schema.json` — Strict JSON verdict schema shared with `adamvangrover/adam` (`schemas/judge.py`).

For hybrid artifacts (e.g., a Python credit-risk agent or a quantitative market-signal script), load multiple rubrics and run Layer 0 tripwires across all applicable domains.

## Core Evaluation Protocol (Layer 0 x Layer 1)

1. **Classify Domain & Load Rubric:** Identify primary and secondary domains (`credit`, `market_commentary`, `software_architecture`). Load the corresponding reference file(s).
2. **Enforce Layer 0 (Non-Compensatory Hard Gate):** Evaluate deterministic tripwires first (from `jsonLogic`, linters/AST checks, or direct inspection).
   - If ANY hard tripwire triggers: set `layer0_status = "FAIL"`, `weighted_score = 0.0`, and `verdict = "REJECT"` (or `"HITL_ESCALATE"` if a formal policy override path exists). Qualitative prose never overrides Layer 0.
   - If required primary evidence, tests, or deterministic signals are missing: set `layer0_status = "HOLD"` and `verdict = "HITL_ESCALATE"` or `"REVISE"`.
3. **Score Layer 1 (Weighted Rubric, 1.0–5.0 Scale):** Score each dimension defined in the domain rubric. Cite exact line numbers, figures, formulas, or claims for every deduction. Compute the weighted score:
   $$\text{Weighted Score} = \sum_{k} w_k \cdot s_k$$
4. **Apply Verdict & Confidence Routing:**
   - `APPROVE`: `layer0_status == "PASS"`, `weighted_score >= 4.0`, `confidence >= 0.85`, no unmitigated defects.
   - `REVISE`: `layer0_status == "PASS"` or `"HOLD"`, `2.5 <= weighted_score < 4.0`, concrete remediation path exists.
   - `HITL_ESCALATE`: `layer0_status == "HOLD"`, `0.50 <= confidence < 0.85`, `positional_conflict == true`, or high-impact action (credit sanctioning, capital allocation, Path A merge/deploy, external publish).
   - `REJECT`: `layer0_status == "FAIL"`, `weighted_score < 2.5`, or `confidence < 0.50`.
5. **Emit Strict Output:** Return the canonical JSON structure defined in `references/output_schema.json` followed by a concise, evidence-cited executive verdict table and the smallest required fixes.

## Adjudication Workflow & Bias Controls

### 1. Pairwise Adversarial Adjudication
When evaluating competing outputs (e.g., 1LoD Underwriter vs. 2LoD Challenger, or Architecture A vs. Architecture B):
- **Position-Swap Check:** Evaluate A vs. B, then mentally/explicitly invert to B vs. A. If ordering flips the winner, set `positional_conflict = true` and escalate to HITL.
- **Length Normalization:** Penalize verbose rhetoric or filler that substitutes prose for empirical proof, closed-form math, or concrete failure analysis.
- **Delta Vector:** Report per-dimension deltas ($\Delta_k = s_k(A) - s_k(B)$) alongside the absolute scores.

### 2. Neuro-Symbolic Hybrid Gating
- Deterministic rules (`jsonLogic`, Rust kernels, AST security checks, unit tests) are authoritative over LLM intuition.
- Qualitative LLM scores never grant credit sanctioning, capital deployment, or production merge authority; they only gate readiness and route to the proper human approval tier.

### 3. Human Alignment Calibration
- Log rubric version, `jsonLogic_version` (if applicable), and prompt timestamp alongside verdicts.
- Track rolling alignment against human Credit Committee / CRO / Principal Engineer verdicts using Cohen's Kappa ($\kappa$), MAE, and Brier Score. Trigger rubric recalibration if rolling $\kappa < 0.85$.

## Gotchas
- Never allow an LLM judge to override deterministic arithmetic, covenant definitions, or P0 security findings.
- Prevent self-reinforcing bias: do not evaluate an artifact using the same prompt persona or template that generated it.
- Never reward speculative fluency when source provenance, reproduction formulas, or edge-case tests are absent.
