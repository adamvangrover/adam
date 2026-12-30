# ConocoPhillips (COP) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Energy | **SIC:** `2911` (Petroleum Refining) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$139.39` | **ADAM Target `[CALCULATED]`:** `$135.69` (`-2.6%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$154.31` (`29` analysts)
- **Target Range (Bear / Base / Bull):** `$105.84` / `$135.69` / `$168.26`
- **4-Model Credit Arbitration:** ADAM `AA` vs. S&P `A-` / Moody's `A2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`2`, FRP=`1`, CICRA=`3`)
- **Model B (Altman Z''):** `5.89` (`SAFE`, Implied `BBB+`)
- **Model C (Merton / KMV):** Distance-to-Default `9.15σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `46.8 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+0` → Qualitative `-1` → 8-K/News `+0` = **`AA`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `9.35%` (DGS10=`5.04%`, Beta=`1.1`) | Near Growth `11.99%` | Terminal g `2.0%`
- **Method Outputs:** 10Y DCF `$171.48` | Peer Comps (`6.92x`) `$147.03` | Fwd P/E `$88.55` | Reverse-DCF Implied FCF CAGR `7.9%`
- **Target Bridge:** Quant Intrinsic `$135.69` → Qual Overlay `+0.0%` → News `+0.0%` = **`$135.69`**
- **Consensus Attribution:** Aligned with Street consensus (-12.1% vs. mean $154.31).

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.55x`, Rating `AA`, Target `$135.69` (`-2.7%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.58x`, Rating `AA`, Target `$118.05` (`-15.3%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.69x`, Rating `AA-`, Target `$97.70` (`-29.9%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.63x`, Rating `AA`, Target `$105.84` (`-24.1%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `0.68x`, Rating `AA-`, Target `$103.12` (`-26.0%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-17`, accession `0001163165-26-000009`)
- Revenue `$51,824.0M` | EBITDA `$24,156.0M` (`46.61%`) | FCF `$9,637.0M` | Debt `$23,300.0M` | Cash `$9,929.0M` | Net Leverage `0.55x`

## 6. Provenance
- Model SHA-256: `796dc3c7ef8b31924a387e605aa31669d740412d02aa3bd563d0b242f032caca` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001163165.json
