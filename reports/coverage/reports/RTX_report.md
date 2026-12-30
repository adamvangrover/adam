# RTX CORPORATION (RTX) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Industrials | **SIC:** `3724` (Aircraft Engines & Engine Parts) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$208.03` | **ADAM Target `[CALCULATED]`:** `$157.36` (`-24.4%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$227.80` (`25` analysts)
- **Target Range (Bear / Base / Bull):** `$122.74` / `$157.36` / `$195.13`
- **4-Model Credit Arbitration:** ADAM `AA-` vs. S&P `BBB+` / Moody's `Baa1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A` (BRP=`2`, FRP=`3`, CICRA=`2`)
- **Model B (Altman Z''):** `4.37` (`SAFE`, Implied `BBB-`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `47.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `A` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AA-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.36%` (DGS10=`5.04%`, Beta=`0.58`) | Near Growth `10.41%` | Terminal g `2.8%`
- **Method Outputs:** 10Y DCF `$175.20` | Peer Comps (`15.14x`) `$149.21` | Fwd P/E `$140.67` | Reverse-DCF Implied FCF CAGR `13.5%`
- **Target Bridge:** Quant Intrinsic `$155.03` → Qual Overlay `+0.0%` → News `+1.5%` = **`$157.36`**
- **Consensus Attribution:** More conservative than Street (-30.9% vs. $227.80) due to live DGS10=5.04% WACC (7.36%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `2.0x`, Rating `AA-`, Target `$157.36` (`-24.4%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `2.08x`, Rating `AA-`, Target `$136.90` (`-34.2%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `2.49x`, Rating `A+`, Target `$113.30` (`-45.5%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `2.27x`, Rating `AA-`, Target `$122.74` (`-41.0%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `2.43x`, Rating `A+`, Target `$119.59` (`-42.5%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-06`, accession `0000101829-26-000006`)
- Revenue `$88,603.0M` | EBITDA `$13,678.0M` (`15.44%`) | FCF `$7,940.0M` | Debt `$37,169.0M` | Cash `$9,880.0M` | Net Leverage `2.0x`

## 6. Provenance
- Model SHA-256: `8fa19d8b924ac44063c92d984c66814850993f18cb4c728cb00fd3fb31db5aed` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000101829.json
