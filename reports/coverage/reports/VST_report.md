# Vistra Corp. (VST) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Utilities | **SIC:** `4911` (Electric Services) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$142.96` | **ADAM Target `[CALCULATED]`:** `$152.94` (`+7.0%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$198.92` (`23` analysts)
- **Target Range (Bear / Base / Bull):** `$119.29` / `$152.94` / `$189.65`
- **4-Model Credit Arbitration:** ADAM `BBB+` vs. S&P `BB+` / Moody's `Ba1` (`RISING_STAR_CANDIDATE`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB+` (BRP=`3`, FRP=`3`, CICRA=`3`)
- **Model B (Altman Z''):** `2.02` (`GREY`, Implied `BB-`)
- **Model C (Merton / KMV):** Distance-to-Default `3.46σ`, 1Y EDF `85.0 bps`, Implied `BBB-`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `56.2 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB+` → Merton `+0` → Altman `+0` → Cyclical `-1` → Secular `+1` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`BBB+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `9.66%` (DGS10=`5.04%`, Beta=`1.38`) | Near Growth `14.0%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `$47.86` | Peer Comps (`11.59x`) `$251.89` | Fwd P/E `$131.09` | Reverse-DCF Implied FCF CAGR `28.4%`
- **Target Bridge:** Quant Intrinsic `$143.61` → Qual Overlay `+7.0%` → News `-0.5%` = **`$152.94`**
- **Consensus Attribution:** More conservative than Street (-23.1% vs. $198.92) due to live DGS10=5.04% WACC (9.66%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `2.34x`, Rating `BBB+`, Target `$152.94` (`+7.0%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `2.44x`, Rating `BBB+`, Target `$133.06` (`-6.9%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `2.93x`, Rating `BBB`, Target `$110.12` (`-23.0%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `2.66x`, Rating `BBB+`, Target `$119.29` (`-16.6%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `2.6x`, Rating `BBB+`, Target `$116.23` (`-18.7%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-27`, accession `0001692819-26-000006`)
- Revenue `$17,586.0M` | EBITDA `$7,863.0M` (`44.71%`) | FCF `$1,318.0M` | Debt `$21,146.0M` | Cash `$2,743.0M` | Net Leverage `2.34x`

## 6. Provenance
- Model SHA-256: `1f5e9c0c67fd890263bfd4611fc611d719cbe6c6630d18725e6573bd86d14c5c` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001692819.json
