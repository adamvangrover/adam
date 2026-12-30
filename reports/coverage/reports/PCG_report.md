# PG&E CORP (PCG) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Utilities | **SIC:** `4931` (Electric & Other Services Combined) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `OUTPERFORM` | **Live Price `[OBSERVED]`:** `$14.74` | **ADAM Target `[CALCULATED]`:** `$16.66` (`+13.0%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$18.16` (`16` analysts)
- **Target Range (Bear / Base / Bull):** `$12.99` / `$16.66` / `$20.66`
- **4-Model Credit Arbitration:** ADAM `B+` vs. S&P `BB` / Moody's `Ba2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B+` (BRP=`3`, FRP=`6`, CICRA=`3`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `3.88σ`, 1Y EDF `55.0 bps`, Implied `BBB`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `443.6 bps` vs. Benchmark `391.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B+` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `-1` → Qualitative `-1` → 8-K/News `+0` = **`B+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.86%` (DGS10=`5.04%`, Beta=`0.95`) | Near Growth `-1.8%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$5.36` | Peer Comps (`10.94x`) `$24.00` | Fwd P/E `$22.68` | Reverse-DCF Implied FCF CAGR `3.0%`
- **Target Bridge:** Quant Intrinsic `$17.35` → Qual Overlay `-4.0%` → News `+0.0%` = **`$16.66`**
- **Consensus Attribution:** Aligned with Street consensus (-8.2% vs. mean $18.16).

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `5.79x`, Rating `B+`, Target `$16.66` (`+13.0%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `6.04x`, Rating `B-`, Target `$14.49` (`-1.7%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `7.24x`, Rating `B-`, Target `$12.00` (`-18.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `6.58x`, Rating `B-`, Target `$12.99` (`-11.9%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `6.44x`, Rating `B-`, Target `$14.33` (`-2.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-12`, accession `0001004980-26-000009`)
- Revenue `$24,935.0M` | EBITDA `$10,679.0M` (`42.83%`) | FCF `$-3,071.0M` | Debt `$62,843.0M` | Cash `$972.0M` | Net Leverage `5.79x`

## 6. Provenance
- Model SHA-256: `505c7c4b26940bb70b7610b2e64fc22f71e26a3158785a5939db28d3a558d1b7` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001004980.json
