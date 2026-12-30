# SOUTHERN CO (SO) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Utilities | **SIC:** `4911` (Electric Services) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$93.51` | **ADAM Target `[CALCULATED]`:** `$84.98` (`-9.1%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$98.75` (`20` analysts)
- **Target Range (Bear / Base / Bull):** `$66.28` / `$84.98` / `$105.38`
- **4-Model Credit Arbitration:** ADAM `BBB` vs. S&P `A-` / Moody's `Baa2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB+` (BRP=`2`, FRP=`6`, CICRA=`2`)
- **Model B (Altman Z''):** `1.37` (`GREY`, Implied `B+`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `61.8 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB+` → Merton `+1` → Altman `+0` → Cyclical `+1` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`BBB`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `6.74%` (DGS10=`5.04%`, Beta=`0.6`) | Near Growth `6.65%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$92.60` | Peer Comps (`12.24x`) `$87.57` | Fwd P/E `$69.76` | Reverse-DCF Implied FCF CAGR `6.8%`
- **Target Bridge:** Quant Intrinsic `$83.31` → Qual Overlay `+0.0%` → News `+2.0%` = **`$84.98`**
- **Consensus Attribution:** Aligned with Street consensus (-13.9% vs. mean $98.75).

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `5.4x`, Rating `BBB`, Target `$84.98` (`-9.1%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `5.62x`, Rating `BB+`, Target `$73.93` (`-20.9%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `6.75x`, Rating `BB+`, Target `$61.19` (`-34.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `6.13x`, Rating `BB+`, Target `$66.28` (`-29.1%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `5.62x`, Rating `BB+`, Target `$64.58` (`-30.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-19`, accession `0000092122-26-000006`)
- Revenue `$29,553.0M` | EBITDA `$13,315.0M` (`45.05%`) | FCF `$-2,935.0M` | Debt `$72,849.0M` | Cash `$981.0M` | Net Leverage `5.4x`

## 6. Provenance
- Model SHA-256: `c39676f5b80b76c660a4bbb40ab3cd0caf4517009076de7778ea87c01f8d2636` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000092122.json
