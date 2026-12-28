---
name: quant-signal-and-replication
description: Autonomous quantitative research, academic paper replication, feature engineering, and out-of-sample signal evaluation workflow for Claude Code and ADAM agent fleets. Use when exploring datasets for survivorship and point-in-time integrity, replicating quantitative finance papers on internal data, running Planner-Researcher-Evaluator backtest loops, or enforcing multiple-testing statistical controls.
---
# Quant Signal Loop and Paper Replication

Structured quantitative research and systematic signal discovery workflow designed for Claude Code and ADAM multi-agent fleets. Enforces strict point-in-time data hygiene, isolated research sandboxes, out-of-sample holdout gating, and multiple-testing statistical adjustments so researchers can focus on capital allocation judgment.

## When to Use

- Exploring new datasets and engineering alpha features or systematic trading signals inside a research codebase.
- Replicating academic papers or broker quant whitepapers (PDFs) against internal historical data and backtesters.
- Running parallel or sequential Planner-Researcher-Evaluator agent loops to propose, code, backtest, and score candidate signals.
- Auditing backtest tear sheets for look-ahead leakage, survivorship bias, turnover friction, and multiple-testing inflation.

## Steps

### 1. Standing Brief Alignment and Pre-Flight Data Hygiene

1. Load the standing research brief defining the internal data catalog schema, backtester API, transaction cost assumptions, and house coding conventions.
2. Before writing any feature or signal code, execute deterministic Python data-quality checks on the target dataset:
   - **Coverage and Gap Audit:** Identify missing timestamps, halted tickers, or schema breaks.
   - **Survivorship Bias Check:** Verify that delisted, acquired, or bankrupt securities are retained in the historical universe at their point-in-time constituent dates.
   - **Point-in-Time (As-Reported) Integrity:** Confirm that fundamental, macro, and alternative data fields use exact public release timestamps rather than restatement dates to prevent look-ahead bias.

### 2. Academic Paper Replication Protocol

1. Parse the input paper or specification into explicit mathematical formulas, universe definitions, rebalancing frequencies, and estimation windows.
2. Reconstruct the methodology in code against internal point-in-time data within an isolated workspace clone.
3. Run the in-sample replication alongside out-of-sample period extensions and parameter perturbation robustness checks.
4. Output a structured replication verdict comparing realized vs. published Sharpe ratio, drawdown, and turnover, accompanied by runnable code and unit tests for human researcher review.

### 3. Multi-Agent Research Loop (Planner -> Researcher -> Evaluator)

1. **Planner Agent:** Formulate economic hypotheses and decompose them into falsifiable mathematical signal specifications.
2. **Researcher Agent (Isolated Sandbox):** Write feature-engineering pipelines, data-quality unit tests, and signal execution code in an isolated copy of the codebase with a strict compute budget cap. Generate the standardized tear sheet reporting annualized return, volatility, Sharpe ratio, maximum drawdown, sub-period stability, and turnover.
3. **Evaluator Agent (Holdout Gate):** Score each candidate signal against house promotion criteria using an out-of-sample holdout dataset and transaction-cost model that the Planner and Researcher agents cannot access.

### 4. Trial Logging and Multiple-Testing Adjustment

1. Append every executed backtest trial (including failed or discarded parameter sweeps) to an immutable trial ledger with a SHA-256 specification hash.
2. Compute multiple-testing adjustments (such as Deflated Sharpe Ratio, Haircut Sharpe Ratio, or Family-Wise Error Rate bounds) scaled by the cumulative number of trials $N_{\text{trials}}$ run across the session.
3. Present only the multiple-testing-adjusted statistics to the quantitative researcher for final capital allocation decisions.

## Gotchas

- **Never grant coding agents access to the holdout set:** The Evaluator node must maintain strict read isolation over out-of-sample validation windows to prevent adaptive overfitting.
- **Log every discarded trial:** Omitting failed feature variations corrupts the multiple-testing denominator and inflates false-discovery risk.
- **Keep research agents out of production execution:** Signal code approved by the research team must pass human engineering code review and regression testing before deployment.
