# Arista Networks, Inc. (ANET) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Information Technology | **SIC:** `3576` (Computer Communications Equipment) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$234.89` | **ADAM Target `[CALCULATED]`:** `$118.75` (`-49.4%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$249.65` (`29` analysts)
- **Target Range (Bear / Base / Bull):** `$92.62` / `$118.75` / `$147.25`
- **4-Model Credit Arbitration:** ADAM `AA-` vs. S&P `A-` / Moody's `A3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A` (BRP=`3`, FRP=`1`, CICRA=`2`)
- **Model B (Altman Z''):** `42.07` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `8.0σ`, 1Y EDF `2.0 bps`, Implied `AA+`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `47.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `A` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AA-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `13.14%` (DGS10=`5.04%`, Beta=`1.8`) | Near Growth `24.0%` | Terminal g `3.5%`
- **Method Outputs:** 10Y DCF `$101.50` | Peer Comps (`22.43x`) `$96.46` | Fwd P/E `$156.52` | Reverse-DCF Implied FCF CAGR `45.9%`
- **Target Bridge:** Quant Intrinsic `$118.16` → Qual Overlay `+0.0%` → News `+0.5%` = **`$118.75`**
- **Consensus Attribution:** More conservative than Street (-52.4% vs. $249.65) due to live DGS10=5.04% WACC (13.14%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `-3.65x`, Rating `AA-`, Target `$118.75` (`-49.4%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `-3.81x`, Rating `AA-`, Target `$103.31` (`-56.0%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `-4.57x`, Rating `A+`, Target `$85.50` (`-63.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `-4.15x`, Rating `AA-`, Target `$92.62` (`-60.6%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `-4.46x`, Rating `A+`, Target `$90.25` (`-61.6%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-17`, accession `0001596532-26-000013`)
- Revenue `$9,005.7M` | EBITDA `$3,928.7M` (`43.62%`) | FCF `$4,252.4M` | Debt `$0.0M` | Cash `$14,359.0M` | Net Leverage `-3.65x`

## 6. Provenance
- Model SHA-256: `2dfcff47a95d2c07a1efbefa18e6589530cfe26836c325e97eb65b78016968ef` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001596532.json
