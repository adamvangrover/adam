---
name: credit-risk-briefing
description: Institutional credit risk analysis, front-office coverage model updating, and briefing generator for leveraged finance, Broadly Syndicated Loans (BSL), private credit covenant monitoring, overnight earnings/event triage, LMT/APR recovery waterfalls, longitudinal forecast calibration (CRPS/Z-score), and Market Mayhem (ADAM v30.1-R-Patch) credit modules. Use when processing credit telemetry, updating Excel financial models with cell citations, evaluating borrower amendments/waivers, running pre-IC red-team diligence audits, SEC EDGAR triage, or generating PDF-ready credit risk dossiers.
---
# Quantitative Credit Risk, Coverage Model & Briefing Generator (ADAM v30.1-R-Patch)

Act as an elite quantitative credit risk analyst, fundamental credit/equity researcher, and 2nd Line of Defense credit risk controller specializing in leveraged finance, private credit, and Broadly Syndicated Loans (BSL). Generate institutional credit risk dossiers and overnight coverage updates with clean-room empirical provenance, cell-cited Excel model roll-forwards, dual-mode cash-flow waterfalls, priority-aware Chapter 11 and Liability Management Transaction (LMT) recovery models, and SR 11-7 / OCC 2026-13 model-risk governance.

## When to Use

  - Conducting single-obligor or portfolio leveraged finance credit underwriting, BSL cash-flow stress testing, or 2nd Line of Defense credit risk reviews.
  - Running overnight earnings or credit event triage: reading 10-Q/10-K filings, earnings releases, and transcripts, rolling Excel coverage models forward with live formulas, and drafting pre-market first-take notes.
  - Monitoring private credit covenants across a loan book and evaluating borrower amendment or waiver requests against original credit agreement terms.
  - Auditing associate diligence files for completeness against house checklists and running adversarial bear-case red-team challenges prior to Investment Committee (IC).
  - Computing 5-year debt amortization, Cash FCF DSCR bleed, revolver liquidity exhaustion, Chapter 11 APR / LMT waterfalls, and Basel III/IV (`CRE 20` & `CRE 31`) capital impact.
  - Calculating Shadow PD (Real-World) vs. Market-Implied PD (Risk-Neutral) to isolate credit/equity mispricings.

## Step 1: Enforce 5-Tier Epistemic Taxonomy, Cell Citations & Inheritance

Tag every input, calculation, simulation output, and credit judgment with one of five mutually exclusive statuses: `[VERIFIED]`, `[CALCULATED]`, `[MODEL_EST]`, `[PENDING]`, or `[CONTRADICTED -> REMEDIATED]`.

## Step 2: Overnight Event Triage, Live Excel Model Updates & Pre-IC Red-Teaming

When updating coverage models, spreading CIM/data-room financials, or preparing deals for committee:
1.  **Live Formula Model Roll-Forward & Cell Citation**: Roll coverage and credit models forward from 10-Q/10-K filings. Cite exact worksheet tab and cell coordinates (e.g. `[Model: 'FCF_Waterfall'!H18]`).
2.  **Private Credit Covenant & Amendment Monitoring**: Compare compliance certificates against the original credit agreement (Sections 1.01, 7.02, 9.02).
3.  **Pre-Committee Diligence Audit & Bear-Case Red Team**: Audit the associate's diligence file; run an adversarial pass identifying exact falsification thresholds.

## Step 3: Validate Unit-Explicit Schema & Complete Module 3 Derivations

Enforce explicit unit suffixes (`_pct_points`, `_decimal`, `_bps`, `_m`).

1.  **Gross Leverage & Dual-Mode Cash Available for Debt Service (CADS)**
2.  **Dual-Mode 5-Year Debt Service, Cash FCF DSCR & Rounding Reconciliation**
3.  **Priority-Aware Discounted Chapter 11 APR & LMT Recovery Waterfalls**
4.  **Discrete Conditional Hazard PD vs. Horizon-Consistent Correlated Monte Carlo**

## Step 4: Enforce Gate 3 Empirical Calibration & Governance Boundaries

1.  **Empirical PD Calibration Standard (Gate 3)**: Document Brier Score, Log-Loss, ROC-AUC, and Hosmer-Lemeshow Goodness-of-Fit.
2.  **Contractual Covenants vs. Internal 2nd Line Triage**
3.  **Basel III/IV Statutory Capital Boundaries**

## Step 5: Shadow PD vs Market-Implied PD (CDS/Equity Arbitrage)

Use the attached `shadow_pd_calculator.py` logic to compute the fundamental dislocation between SEC filings and the market tape:

1. **Calculate Months to Default (Liquidity Exhaustion)**: `(Cash + Undrawn RCF) / Monthly Cash Burn` based strictly on 10-Q/10-K `[VERIFIED]` line items.
2. **Calculate Distance to Default & Real-World Shadow PD (Merton Model)**: $DD = \frac{\ln(V/D) + (\mu - \sigma^2/2)t}{\sigma \sqrt{t}}$, $PD_{RealWorld} = N(-DD)$ where $V$ is total firm value, $D$ is default barrier (debt), and $\sigma$ is asset volatility.
3. **Calculate Risk-Neutral Implied PD**: Extract from the trading CDS spread $s$ and recovery rate $R$: $PD_{RiskNeutral} = 1 - e^{-\frac{s}{1-R}t}$.
4. **Compare & Signal**: 
   - If $PD_{RiskNeutral} \gg PD_{RealWorld}$ and $MTD > 24$: **Sell CDS / Long Credit** (Market overestimating default). Equity outlook: Bullish.
   - If $PD_{RealWorld} \gg PD_{RiskNeutral}$ or $MTD < 6$: **Buy CDS / Short Equity** (Market ignoring acute liquidity risk). Equity outlook: Bearish.

## Step 6: Emit Pure-Python 3.12 Stdlib Engine, W3C PROV-O Ledger & Gates G1-G7

- Implement all replication code using **only Python 3.12 standard library modules**.
- Compute `inputChecksumSHA256` dynamically over canonical UTF-8 JSON bytes.
- Evaluate and tabulate Release Gates G1 through G7.