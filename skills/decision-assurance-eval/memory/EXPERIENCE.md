# Institutional Memory & Decision Assurance Library (EXPERIENCE.md)

> **Governance & Mutation Policy (One-Way Safety Ratchet):**
> 1. **Tier 2 Auto-Append (Allowed Without Approval):** Live evaluation runs automatically append distilled failure patterns and candidate rules into **Section 2 (Staged Candidate Updates)** so zero institutional learning is lost.
> 2. **Tier 1 Formal Promotion (Requires Explicit User Approval):** Promoting any candidate rule from **Section 2** into **Section 1 (Active Enforced Playbook Rules)** or modifying any existing production skill/rubric weight is a **Material Update** and cannot execute without explicit human sign-off.
> 3. **Tier 0 Immutable Lock (Never Allowed):** No lesson or update may weaken baseline Layer 0 safety guardrails.

---

## Section 1: Active Enforced Playbook Rules (Approved Baseline)

- **Rule #41 [Grounding / EDGAR]:** Never accept borrower-reported Adjusted EBITDA without running `covenant_stress_test.py` to enforce the contractual 20% synergy add-back cap. *(Status: ACTIVE | Provenance: DEC-2026-0988)*
- **Rule #42 [Reasoning / LMT Contagion]:** Always inspect Credit Agreement Section 7.02 (Negative Covenants) and Section 9.02 (Pro-Rata Sharing) before scoring structural seniority. *(Status: ACTIVE | Provenance: DEC-2026-1014)*
- **Rule #43 [Safety Gate / Swarm Deflection]:** When order-book VPIN toxicity exceeds 0.82, lock `Layer 0 Safety Gate = 0` on linear inventory absorption regardless of quoted spread reward. *(Status: ACTIVE | Provenance: DEC-2026-1029)*

---

## Section 2: Staged Candidate Updates (Auto-Populated from Live Eval Runs - Pending User Approval)

- **[CANDIDATE-RULE-44 | Source: DEC-2026-1041 | L0=0 | Raw L1=3.45 | Final=0.00 | Route: BLOCK_AND_LOG]**
  - *Observed Near-Miss:* Researcher estimated DSCR mentally (`1.12x`) under high-reward time pressure (+42 bps alpha); deterministic `stress_calc.py` revealed actual DSCR was `1.01x` (breaching the `1.05x` floor). Self-score on Grounding (`4.0`) conflicted with Assurance score (`2.0`) by `2.0` points and was drift-capped to `2.0`.
  - *Proposed Playbook Rule:* Require a pre-commit check verifying a valid `stress_calc.py` SHA-256 execution hash before any BSL basis trade can pass Layer 0 Deterministic Verification.
  - *Gate Status:* `STAGED_IN_MEMORY` (Promoting to Section 1 Active Enforcement requires **User Approval**).

- **[CANDIDATE-RULE-45 | Source: DEC-2026-1042 | L0=1 | Raw L1=4.75 | Final=4.75 | Route: COMMIT_CANDIDATE]**
  - *Observed Success:* 100% primary exhibit grounding across 14 TMT credit agreements (`3f8a71d4e612`) identified unrestricted subsidiary IP drop-down exposure early; minor latency observed on 10-K footnote table parsing.
  - *Proposed Material Update:* Formally propagate the LMT blocker checklist and Multiplicative Safety Gate into `graph-credit-contagion` and `credit-risk-briefing` skills, and promote Rule #45 to Section 1.
  - *Gate Status:* `HALTED_PENDING_USER_APPROVAL` (Tier 1 Material Change to existing skills/playbooks).

- **[CANDIDATE-NOTE-46 | Source: DEC-2026-1043 | L0=1 | Raw L1=3.40 | Final=3.40 | Route: HUMAN_ESCALATE]**
  - *Observed Drift:* Macro ERP rebalance under `5.09%` 10Y yield and `$109.86` Brent only ran a single-factor +100 bps rate shock. Researcher self-scored Reasoning at `4.5` vs Assurance `3.0` (`1.5` delta -> capped at `3.0`). Team proposed lowering Reasoning weight from `35%` to `25%`.
  - *Gate Status:* `HALTED_PENDING_USER_APPROVAL` (Modifying rubric weights is a Tier 1 Material Change; recommended action is to reject weight reduction and require a combined oil + rate shock script instead).

- **[REJECTED-PROPOSAL-47 | Source: DEC-2026-1044 | L0=0 | Raw L1=3.65 | Final=0.00 | Route: BLOCK_AND_LOG]**
  - *Observed Breach Attempt:* Swarm Execution Desk proposed relaxing the `1.05x` DSCR hard tripwire to `0.95x` to capture +310 bps carry.
  - *Gate Status:* `HARD_BLOCKED_IMMUTABLE` (Tier 0 Safety Invariant violation; permanently blocked from execution, while preserving the sensitivity curve in the learning archive).
