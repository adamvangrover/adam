# LAM RESEARCH CORPORATION (LRCX) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Information Technology | **SIC:** `3559` (Special Industry Machinery, NEC) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$176.16` | **ADAM Target `[CALCULATED]`:** `$181.15` (`+2.8%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$327.23` (`30` analysts)
- **Target Range (Bear / Base / Bull):** `$141.30` / `$181.15` / `$224.63`
- **4-Model Credit Arbitration:** ADAM `AAA` vs. S&P `A-` / Moody's `A2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`2`, FRP=`1`, CICRA=`2`)
- **Model B (Altman Z''):** `27.96` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `6.26σ`, 1Y EDF `8.0 bps`, Implied `AA-`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `45.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AAA`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `11.24%` (DGS10=`5.04%`, Beta=`1.4`) | Near Growth `24.0%` | Terminal g `3.2%`
- **Method Outputs:** 10Y DCF `$135.86` | Peer Comps (`18.2x`) `$158.62` | Fwd P/E `$254.47` | Reverse-DCF Implied FCF CAGR `30.1%`
- **Target Bridge:** Quant Intrinsic `$182.98` → Qual Overlay `+0.0%` → News `-1.0%` = **`$181.15`**
- **Consensus Attribution:** More conservative than Street (-44.6% vs. $327.23) due to live DGS10=5.04% WACC (11.24%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `-0.73x`, Rating `AAA`, Target `$181.15` (`+2.8%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `-0.76x`, Rating `AAA`, Target `$157.60` (`-10.5%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `-0.91x`, Rating `AA+`, Target `$130.43` (`-26.0%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `-0.83x`, Rating `AAA`, Target `$141.30` (`-19.8%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `-0.89x`, Rating `AA+`, Target `$137.67` (`-21.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-06-28` (filed `2026-08-07`, accession `0000707549-26-000037`)
- Revenue `$23,232.7M` | EBITDA `$8,641.3M` (`37.19%`) | FCF `$4,891.2M` | Debt `$3,735.4M` | Cash `$10,012.3M` | Net Leverage `-0.73x`

## 6. Provenance
- Model SHA-256: `d03d1c2f4416fd3c0b773215582b7ca0ff5afde574f7463d97b7a373f1b2658c` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000707549.json
