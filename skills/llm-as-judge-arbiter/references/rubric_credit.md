# Domain Rubric: Credit Logic & Reasoning (v2.0)

Applies to credit underwriting dossiers, leveraged finance / BSL memos, private credit covenant reviews, LMT / distressed recovery analyses, financial model documentation, and 1LoD vs. 2LoD risk debates under Federal Reserve SR 11-7 and OCC 2026-13 standards.

## Layer 0: Non-Compensatory Hard Tripwires (`FAIL` = Auto-Reject / Override Required)

Trigger `layer0_status = "FAIL"` if ANY condition holds:
1. **Fabricated or Unsourced Financials:** Core financial figures, debt tranches, or covenant terms lack primary source provenance (SEC EDGAR, credit agreement, audited financials, Bloomberg/FRED) or contain hallucinated identifiers.
2. **Arithmetic / Reconciliation Break:** Numerical derivations fail to reconcile across periods or statements beyond a `$0.01M` rounding tolerance, or root-finding/iterative solvers fail convergence (`residual >= 1e-6`).
3. **Hard Credit Policy Tripwire Breach (Unflagged):** Proposal recommends approval without flagging mandatory override when `DSCR < 1.05x`, `Gross Leverage > 6.50x`, or unhedged floating-rate debt `> 75%`.
4. **Bespoke Facility PD Violation:** Assigns a bespoke facility-level PD instead of dual obligor PD (Model Alpha & Model Beta) mapped to structural facility ratings + LGD.
5. **Material LMT / Structural Subordination Blind Spot:** Omits obvious unrestricted subsidiary drop-downs, non-pro-rata priming uptiers, double-dip mechanics, or collateral leakage in a distressed/leveraged credit where document flexibility permits it.

## Layer 1: Weighted Dimensions (1.0–5.0 Scale)

| Dimension | Weight | 5.0 (Institutional Benchmark) | 3.0 (Adequate / Needs Revision) | 1.0 (Unacceptable) |
| :--- | :---: | :--- | :--- | :--- |
| **1. Empirical Groundedness & Provenance** | 0.25 | Every figure, ratio, and clause maps to a primary source with consistent epistemic tags (`[OBSERVED]`, `[CALCULATED]`, `[MODEL EST.]`, `[PENDING]`). | Mostly sourced; minor tagging gaps or secondary citations without primary verification. | Uncited claims, mixed estimates/actuals, or fabricated numbers. |
| **2. Downside & Tail-Risk Completeness** | 0.25 | Models amortization walls, working capital seasonality, non-linear rate/cash-flow decay, covenant headroom, and LMT/APR recovery waterfalls. | Standard linear downside case; misses liquidity trough, refinancing cliff, or covenant leakage. | Assumes equity solvency despite periodic cash insolvency; ignores downside mechanics. |
| **3. Analytical & Mathematical Rigor** | 0.20 | Closed-form formulas shown without skipped steps; units explicit; cash flow, leverage, and waterfall math reconcile cleanly. | Correct directional conclusions but skips intermediate math or has minor unit/rounding sloppiness. | Broken formulas, double-counted add-backs, or non-reconciling statements. |
| **4. Policy & Supervisory Compliance** | 0.15 | Explicit alignment with internal lending limits, single-obligor caps, SNC classification rules, and SR 11-7 / OCC 2026-13 governance. | Mentions policy constraints qualitatively without testing explicit thresholds or override tiers. | Violates supervisory standards or treats LLM score as sanctioning authority. |
| **5. Conciseness & Structural Clarity** | 0.15 | Objective, executive-ready prose; clean Markdown tables with explicit units; zero marketing hyperbole. | Readable but verbose, buried thesis, or inconsistent table units. | Promotional tone, walls of text, or ambiguous risk recommendation. |
