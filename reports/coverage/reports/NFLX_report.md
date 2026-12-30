# Netflix, Inc. (NFLX) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Communication Services | **SIC:** `7841` (Services-Video Tape Rental) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$62.42` | **ADAM Target `[CALCULATED]`:** `$69.00` (`+10.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$83.24` (`44` analysts)
- **Target Range (Bear / Base / Bull):** `$53.82` / `$69.00` / `$85.56`
- **4-Model Credit Arbitration:** ADAM `AA+` vs. S&P `A` / Moody's `A3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`2`, FRP=`1`, CICRA=`2`)
- **Model B (Altman Z''):** `13.82` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `9.74σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `46.0 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`AA+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.63%` (DGS10=`5.04%`, Beta=`0.84`) | Near Growth `12.22%` | Terminal g `3.5%`
- **Method Outputs:** 10Y DCF `$70.12` | Peer Comps (`17.2x`) `$62.53` | Fwd P/E `$74.35` | Reverse-DCF Implied FCF CAGR `9.9%`
- **Target Bridge:** Quant Intrinsic `$69.00` → Qual Overlay `+0.0%` → News `+0.0%` = **`$69.00`**
- **Consensus Attribution:** More conservative than Street (-17.1% vs. $83.24) due to live DGS10=5.04% WACC (8.63%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.51x`, Rating `AA+`, Target `$69.00` (`+10.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.53x`, Rating `AA+`, Target `$60.03` (`-3.8%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.63x`, Rating `AA`, Target `$49.68` (`-20.4%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.57x`, Rating `AA+`, Target `$53.82` (`-13.8%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `0.53x`, Rating `AA+`, Target `$64.17` (`+2.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-01-23`, accession `0001065280-26-000034`)
- Revenue `$45,183.0M` | EBITDA `$13,660.0M` (`30.23%`) | FCF `$9,461.0M` | Debt `$15,132.4M` | Cash `$8,223.0M` | Net Leverage `0.51x`

## 6. Provenance
- Model SHA-256: `4ba936eeea580df54bf390b6a1453f7bd65a3dd677e9f58c27c95340095513ba` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001065280.json
