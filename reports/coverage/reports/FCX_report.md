# Freeport-McMoRan Inc. (FCX) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Materials | **SIC:** `1000` (Metal Mining) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$50.15` | **ADAM Target `[CALCULATED]`:** `$33.12` (`-34.0%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$73.68` (`22` analysts)
- **Target Range (Bear / Base / Bull):** `$25.83` / `$33.12` / `$41.07`
- **4-Model Credit Arbitration:** ADAM `A-` vs. S&P `BBB-` / Moody's `Baa3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A` (BRP=`3`, FRP=`1`, CICRA=`3`)
- **Model B (Altman Z''):** `4.45` (`SAFE`, Implied `BBB-`)
- **Model C (Merton / KMV):** Distance-to-Default `5.42σ`, 1Y EDF `18.0 bps`, Implied `A`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `52.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `A` → Merton `+0` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+0` → Qualitative `-1` → 8-K/News `+0` = **`A-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `11.9%` (DGS10=`5.04%`, Beta=`1.75`) | Near Growth `5.44%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$5.75` | Peer Comps (`8.74x`) `$52.30` | Fwd P/E `$40.83` | Reverse-DCF Implied FCF CAGR `45.2%`
- **Target Bridge:** Quant Intrinsic `$32.96` → Qual Overlay `+0.0%` → News `+0.5%` = **`$33.12`**
- **Consensus Attribution:** More conservative than Street (-55.0% vs. $73.68) due to live DGS10=5.04% WACC (11.9%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.65x`, Rating `A-`, Target `$33.12` (`-34.0%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.68x`, Rating `A-`, Target `$28.81` (`-42.6%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.81x`, Rating `BBB+`, Target `$23.85` (`-52.4%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.74x`, Rating `A-`, Target `$25.83` (`-48.5%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `0.79x`, Rating `BBB+`, Target `$25.17` (`-49.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-13`, accession `0000831259-26-000012`)
- Revenue `$25,186.0M` | EBITDA `$8,762.0M` (`34.79%`) | FCF `$1,116.0M` | Debt `$10,030.0M` | Cash `$4,335.0M` | Net Leverage `0.65x`

## 6. Provenance
- Model SHA-256: `69a120284f52fbc6d5ec649add279c047c696b4aa17f5962a074022deb03189c` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000831259.json
