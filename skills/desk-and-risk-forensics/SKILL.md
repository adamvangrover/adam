---
name: desk-and-risk-forensics
description: Read-only trading execution forensics, TCA markout analysis, dealer quote parsing, and longitudinal middle-office risk commentary workflow for ADAM and Claude. Use when diagnosing anomalous fills, latencies, or P&L breaks out of the production path, running sandboxed TCA and venue comparisons, parsing dealer runs and broker chats into structured quotes, or investigating daily risk limit breaches.
---
# Desk Execution and Risk Forensics

Portable front-office trading desk and middle-office risk management workflow. Combines sandboxed transaction cost analysis (TCA), strictly read-only execution incident diagnosis, high-throughput dealer quote parsing, and longitudinal daily risk limit commentary.

## When to Use

- Running standard trading desk analyses in a sandbox, including Transaction Cost Analysis (TCA), markouts, P&L explain, event studies, and venue comparisons.
- Investigating anomalous fills, execution latencies, order-routing issues, or intraday P&L discrepancies across FIX logs, tick data, and configuration files.
- Parsing unstructured dealer runs, axes, broker emails, and chat transcripts into structured quote histories and market color.
- Drafting daily middle-office risk commentary across desks and asset classes, investigating deterministic risk limit breaches, and designing coherent stress scenarios.

## Steps

### 1. Enforce Out-of-Path Read-Only Production Safety (Layer 0 Gate)

1. Verify that all diagnostic and analytical agents operate inside an isolated sandbox with strictly read-only access to production FIX logs, tick stores, order routers, and position engines.
2. Never execute agentic loops inside the latency-critical trading path or mutate live trading configurations directly.

### 2. Sandboxed Desk Analytics and Execution Incident Forensics

1. For trader requests (TCA, markout curves, venue toxicity comparisons, or cross-asset relative value under rate/volatility shocks), pull prices via market-data connectors, run exact pricing and statistical calculations in Python code, and generate a reproducible notebook with charts.
2. When fills, latencies, or P&L appear anomalous:
   - Gather empirical evidence across read-only execution logs, market tick data, and router configuration files.
   - Rank the most probable root causes with supporting timestamped log anchors.
   - Package any recommended code or configuration remediation, along with unit and smoke tests, as a Git Pull Request (PR) for a human engineer to review and merge.

### 3. High-Volume Dealer Run and Quote Parsing

1. Route unstructured dealer runs, axes, voice/chat transcripts, and broker emails through a fast parser pipeline to extract normalized JSON records (`timestamp`, `dealer`, `instrument`, `bid_px`, `ask_px`, `bid_size`, `ask_size`, `axe_direction`, `notes`).
2. Validate extracted quotes against security-master identifiers and append them to the desk's historical quote store.

### 4. Longitudinal Risk Commentary and Limit Breach Investigation

1. Read overnight positions, factor sensitivities, market moves, and the outputs of deterministic risk-limit, concentration, and investment-guideline scripts.
2. Retain longitudinal context from prior days' risk reports to explain day-over-day risk changes by desk and asset class and flag positions approaching risk limits.
3. Whenever deterministic code flags a limit breach or near-breach:
   - Trace and identify the exact trades and price moves that caused the breach.
   - Provide an initial severity assessment, log the complete reasoning trace, and draft the breach escalation note for the human risk manager to review and sign off.
4. Propose coherent multi-asset stress scenarios, execute them through the firm's deterministic risk engine alongside historical replay scenarios, and decompose which positions drive tail P&L.

## Gotchas

- **Never alter live trading systems:** Any fix to execution routing, pricing logic, or risk limits must be submitted as a reviewed Pull Request (PR) and approved by a human owner.
- **Deterministic code triggers all limit flags:** Rely on tested, auditable code to detect risk limit or concentration breaches; use the agent to trace the offending trades and explain the drivers.
- **Maintain pod and desk data boundaries:** Ensure cross-asset queries and risk commentary strictly respect the authenticated user's desk and pod permissions.
