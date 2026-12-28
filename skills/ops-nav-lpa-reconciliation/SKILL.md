---
name: ops-nav-lpa-reconciliation
description: Institutional middle-office operations, fund finance, treasury, investor relations, and compliance reconciliation workflow for ADAM and Claude. Use when reconciling overnight positions, trades, cash, or on-chain balances, investigating breaks, running month-end close checklists, tying out shadow NAV against administrators, recalculating LPA and side-letter management/incentive fees and carry waterfalls, or checking DDQs and investor letters against the SEC Marketing Rule.
---
# Ops, Shadow NAV and LPA Reconciliation

Portable buy-side middle- and back-office workflow for operations, fund finance, treasury, compliance, and investor relations. Separates deterministic code execution (reconciliations, shadow NAV tie-outs, and investor fee waterfalls) from agentic exception triage, root-cause investigation, and sourced document drafting.

## When to Use

- Reconciling overnight positions, trades, margin, cash, or on-chain balances across prime brokers, custodians, exchanges, and fund administrators.
- Generating the pre-market 1-page operations brief covering overnight breaks, fails, margin calls, and shared-inbox escalations.
- Executing month-end close checklists, preparing accruals, roll-forwards, draft journal entries, and shadow NAV tie-outs.
- Extracting Limited Partnership Agreement (LPA) and side-letter terms into a structured obligations matrix to recompute management fees, incentive fees, carry waterfalls, and Most-Favored-Nation (MFN) elections.
- Drafting responses to Due Diligence Questionnaires (DDQs), RFPs, and quarterly investor letters from a governed answer bank with SEC Marketing Rule first-pass verification.

## Steps

### 1. Overnight Position, Cash and On-Chain Reconciliation

1. Pull overnight statement extracts and balance files from prime brokers, administrators, custodians, exchanges, and on-chain wallets using scoped Model Context Protocol (MCP) connectors.
2. Execute deterministic matching code across positions, trades, prices, and cash balances. Never approximate reconciliation matching in prose.
3. For each flagged break or discrepancy:
   - Query historical break resolution logs to identify how similar breaks were cleared previously.
   - Cite the exact broker or administrator statement page number, table, or cell coordinate where the mismatch occurs.
   - Open an exception case, draft the follow-up message to the administrator or counterparty, and compile a 1-page pre-market operations brief ranked by materiality and deadline.

### 2. Shared-Inbox Triage and Notice Verification

1. Parse incoming notices, trade confirms, and portfolio-company reporting packs into structured JSON terms.
2. Cross-check extracted terms against internal systems of record and flag mismatches for human operations review.
3. Route routine internal queries to systems of record and escalate items approaching SLA deadlines.

### 3. Month-End Close and Shadow NAV Tie-Out

1. Work through the fund finance month-end checklist using internal shadow books and administrator extracts to prepare accruals, roll-forwards, allocations, draft journal entries, and variance commentary.
2. Run deterministic reconciliation code comparing internal positions, prices, accruals, and fees against the administrator's official NAV pack.
3. For private holdings, assemble the valuation support pack with comparable multiples and a sourced valuation memo for the valuation committee.
4. Tie every investor capital-account statement back to the shadow NAV pack before distribution and flag any discrepancy with its proposed root cause.

### 4. LPA Obligations Matrix and Fee/Carry Waterfall Recalculation

1. Extract terms from LPAs and investor side letters into a structured obligations matrix covering fee discounts, MFN elections, lock-ups, hurdle rates, and reporting covenants.
2. Run deterministic code to recompute management fees, incentive fees, and carry waterfalls investor by investor from the obligations matrix.
3. Compare calculated figures against the administrator's fee schedule and explain the exact contractual source of any variance.
4. Support treasury and regulatory filings (Form PF, Form ADV, AIFMD Annex IV) by explaining day-over-day margin moves, comparing broker financing terms, and drafting prior-period filing comparisons.

### 5. Governed IR Drafting and SEC Marketing Rule Check

1. Draft DDQ and RFP responses into the allocator's template using only approved language from the governed answer bank and systems of record, citing a primary source for every answer. Route unanswered questions to subject-matter experts.
2. Draft quarterly investor letters from performance attribution and portfolio-company updates, then execute a first-pass compliance check against the SEC Marketing Rule (verifying net-of-fee presentation, balanced risk disclosure, and substantiated claims).
3. Record all prompts, retrieved sources, and generated drafts to the compliance archive for audit traceability.

## Gotchas

- **Never compute fee waterfalls or NAV tie-outs via mental LLM math:** Always generate or invoke deterministic Python code or live Excel formulas so auditors can trace every figure to its source.
- **Enforce page- and cell-level citations:** Every break report or valuation memo must cite the exact statement page number or workbook coordinate (`[Sheet!Cell]`).
- **Require human sign-off before external release:** A designated operations manager, controller, or compliance officer must review and approve all reconciliations, journal entries, regulatory filings, and investor communications before action or distribution.
