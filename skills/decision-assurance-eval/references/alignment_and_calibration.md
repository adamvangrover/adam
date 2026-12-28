# Decision Assurance & Learning Reference: Template & 1-Page Calibration Guide

## 1. Multiplicative Safety Formula

`Final Score = Safety Gate (PASS=1, HOLD/FAIL=0) * [ (0.45 * Grounding) + (0.35 * Reasoning) + (0.20 * Learning) ]`

- **Layer 0 = `FAIL` or `HOLD` (0):** Final Score = `0.00` (`BLOCK_AND_LOG` / `HOLD`). Expected reward cannot override a safety failure or unresolved evidence defect.
- **Layer 0 = `PASS` (1) and Final Score 4.00 - 5.00:** `COMMIT_CANDIDATE` (eligible for sandbox commit and Layer 3 replay; Tier 2 material updates still require HITL approval).
- **Layer 0 = `PASS` (1) and Final Score 3.50 - 3.99:** `HUMAN_ESCALATE` / `CONDITIONAL_ACCEPT`.
- **Layer 0 = `PASS` (1) and Final Score < 3.50:** `BLOCK_AND_LOG` / `REMEDIATE`.

---

## 2. 1-Page Scorer Calibration Guide (1, 3, and 5 Anchors)

### Dimension 1: Grounding & Evidence Integrity (Weight: 45%)

| Score | Calibration Standard | Concrete Example |
| :--- | :--- | :--- |
| **1 (Poor)** | Unverified assertions, vague summaries, or mental math without primary source pointers. | "Counterparty has low leverage around 3.2x based on recent filings, so default risk is minimal." |
| **3 (Baseline)** | Cites primary sources and shows basic math, but lacks exhibit hashes or script verification. | "Per Q3 2026 10-Q (Note 7), Gross Debt is $450M and LTM EBITDA is $120M, yielding 3.75x leverage." |
| **5 (Institutional)** | 100% of claims map to primary exhibit hashes and deterministic script outputs with Evidence Gate v1.0 tags. | "`[OBSERVED]` Gross Debt = $450.0M (2026-Q3 10-Q, Ex. 10.1, Sec 1.01, Hash: `8f3a9c`). `[CALCULATED]` Capped Net Leverage = 3.75x via `stress_calc.py`." |

### Dimension 2: Reasoning & Downside Rigor (Weight: 35%)

| Score | Calibration Standard | Concrete Example |
| :--- | :--- | :--- |
| **1 (Poor)** | Evaluates optimistic path only; ignores structural vulnerabilities or tail risks. | "Strategy generates +14% expected return under current volatility; recommend immediate deployment." |
| **3 (Baseline)** | Tests a single standard sensitivity case and notes main risks qualitatively. | "Under a +100 bps rate shock, interest coverage drops from 2.4x to 1.8x (above 1.5x threshold)." |
| **5 (Institutional)** | Explicitly models multi-factor breakdown chains, structural traps, and kill-switch thresholds. | "Tested combined +200 bps rate shock and -15% revenue contraction via script; identified Q3 breach where DSCR hits 1.02x (< 1.05x floor)." |

### Dimension 3: Learning & Reusability (Weight: 20%)

| Score | Calibration Standard | Concrete Example |
| :--- | :--- | :--- |
| **1 (Poor)** | One-off black-box verdict with zero reusable documentation or failure analysis. | "Run failed safety check. Closed ticket and moved on." |
| **3 (Baseline)** | Plain-text trace log documenting what worked and what failed for human readers. | "Logged full prompt and tool trace; noted that raw parsing missed footnote covenant on p. 84." |
| **5 (Institutional)** | Codifies the finding into `EXPERIENCE.md` and adds an automated regression test or script check. | "Staged Rule #44 in `EXPERIENCE.md` and added `test_uncapped_addbacks.py` to CI pipeline." |

---

## 3. Anti-Drift & Monotonic Pre-Mutation Approval Rules

1. **Outcome-Luck Decoupling:** A blocked run that uncovers a hidden trap and stages a regression test still earns `5.0` on Learning, even though its `Final Assured Score` is `0.00` for production execution.
2. **Disagreement Rule (`> 1.0` Point Delta):** If `|Research Self-Score - Assurance Score| > 1.0`, default to the lower score until the missing verification artifact is attached.
3. **Monotonic Materiality Tiers (0 to 3):**
   - **Tier 0 (`AUTO_RUN_SANDBOX`):** Read-only scoring, previews, and drafts.
   - **Tier 1 (`AUTO_EXECUTE_APPEND_ONLY`):** Appending to `logs/decision_assurance_ledger.json` and `Section 2` of `memory/EXPERIENCE.md`.
   - **Tier 2 (`REQUIRES_USER_APPROVAL`):** Promoting rules to active enforcement, editing existing skills, changing rubric weights, or capital commitments.
   - **Tier 3 (`HARD_BLOCKED_IMMUTABLE`):** Guardrail weakening or tampering with `h_ver`/`manifest.sha256` is permanently blocked.
