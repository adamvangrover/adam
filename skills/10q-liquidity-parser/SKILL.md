---
name: 10q-liquidity-parser
description: Extracts FHLB reliance and CRE NPL logic from 10-Q filings. Use when a regional bank breaches the 0.85x PTBV threshold to isolate structural distress and eliminate False Discovery Rate (FDR) noise.
---
# 10-Q Liquidity & Asset Quality Parser

Autonomous sub-agent parser designed to evaluate structural banking distress via SEC 10-Q filings. It acts as a deterministic secondary gate for Whalescanner Algorithm 2B (Maturity Wall / FHLB Dependence).

## When to Use
- When a regional bank or deep-value financial target breaches the `Price/TBV < 0.85x` threshold.
- When validating if a PTBV discount is driven by actionable credit deterioration or just market noise.
- When analyzing 10-Q XBRL data for FHLB borrowing capacity and Commercial Real Estate (CRE) Non-Performing Loan (NPL) velocity.

## Extraction & Calculation Steps

1. **Document Ingestion**: Target the latest 10-Q (or 10-K) SEC EDGAR filing for the specified financial institution.
2. **Isolate Liquidity/Borrowing Tables**: Locate the "Borrowings", "Short-Term Debt", or "Deposits and Borrowings" tables.
3. **Calculate Short-Term Reliance**:
   - Extract `Short-Term Borrowings` and `FHLB Advances`.
   - Extract `Total Liabilities`.
   - Compute: `Reliance Ratio = (Short-Term Borrowings + FHLB Advances) / Total Liabilities`
4. **Isolate Asset Quality Tables**: Locate the "Asset Quality", "Non-Performing Assets", or "Loan Portfolio" tables.
5. **Calculate CRE NPL Delta**:
   - Extract current quarter `CRE Non-Performing Loans (NPL)` and prior quarter `CRE NPL`.
   - Calculate the Quarter-over-Quarter (QoQ) delta in basis points (bps).
6. **Apply Algorithm 2B Logic Gate**:
   - IF `Reliance Ratio > 15%` OR `CRE NPL Delta > +200 bps`, output a **VALIDATED DISTRESS** signal.
   - Otherwise, output **NOISE CANCELLED** (meaning the valuation drop is likely algorithmic or macro-driven, not structural).

## Gotchas
- Ensure you strictly differentiate between total borrowing *capacity* vs. *outstanding advances* when parsing FHLB tables. Only use outstanding advances for the Reliance Ratio.
- Always verify the denominator for Total Liabilities to prevent skewed reliance metrics.
