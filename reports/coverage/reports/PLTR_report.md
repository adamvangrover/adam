# Palantir Technologies Inc. (PLTR) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Information Technology | **SIC:** `7372` (Services-Prepackaged Software) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$212.74` | **ADAM Target `[CALCULATED]`:** `$47.03` (`-77.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$224.84` (`33` analysts)
- **Target Range (Bear / Base / Bull):** `$36.68` / `$47.03` / `$58.32`
- **4-Model Credit Arbitration:** ADAM `A` vs. S&P `BBB-` / Moody's `Baa3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB+` (BRP=`4`, FRP=`1`, CICRA=`3`)
- **Model B (Altman Z''):** `255.13` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `50.2 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB+` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`A`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `12.82%` (DGS10=`5.04%`, Beta=`1.73`) | Near Growth `14.0%` | Terminal g `3.8%`
- **Method Outputs:** 10Y DCF `$21.19` | Peer Comps (`25.03x`) `$45.99` | Fwd P/E `$73.90` | Reverse-DCF Implied FCF CAGR `55.0%`
- **Target Bridge:** Quant Intrinsic `$47.03` → Qual Overlay `+0.0%` → News `+0.0%` = **`$47.03`**
- **Consensus Attribution:** More conservative than Street (-79.1% vs. $224.84) due to live DGS10=5.04% WACC (12.82%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `-3.08x`, Rating `A`, Target `$47.03` (`-77.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `-3.21x`, Rating `A`, Target `$40.92` (`-80.8%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `-3.85x`, Rating `A-`, Target `$33.86` (`-84.1%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `-3.5x`, Rating `A`, Target `$36.68` (`-82.8%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `-3.21x`, Rating `A`, Target `$35.74` (`-83.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-17`, accession `0001321655-26-000011`)
- Revenue `$7,288.3M` | EBITDA `$3,355.3M` (`46.04%`) | FCF `$2,100.6M` | Debt `$225.3M` | Cash `$10,561.5M` | Net Leverage `-3.08x`

## 6. Provenance
- Model SHA-256: `627a857149534acab6714466c3b4bbc5bc20442362aaa652c5fb830dfa3958ee` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001321655.json
