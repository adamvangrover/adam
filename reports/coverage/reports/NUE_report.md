# NUCOR CORPORATION (NUE) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Materials | **SIC:** `3312` (Steel Works, Blast Furnaces & Rolling Mills (Coke Ovens)) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$280.16` | **ADAM Target `[CALCULATED]`:** `$259.95` (`-7.2%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$306.19` (`16` analysts)
- **Target Range (Bear / Base / Bull):** `$202.76` / `$259.95` / `$322.34`
- **4-Model Credit Arbitration:** ADAM `A-` vs. S&P `A-` / Moody's `Baa1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A-` (BRP=`3`, FRP=`2`, CICRA=`3`)
- **Model B (Altman Z''):** `9.46` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `8.86σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `52.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `A-` → Merton `+1` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+0` → Qualitative `-1` → 8-K/News `+0` = **`A-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `9.56%` (DGS10=`5.04%`, Beta=`1.12`) | Near Growth `12.08%` | Terminal g `2.0%`
- **Method Outputs:** 10Y DCF `$277.26` | Peer Comps (`8.09x`) `$254.56` | Fwd P/E `$234.24` | Reverse-DCF Implied FCF CAGR `12.3%`
- **Target Bridge:** Quant Intrinsic `$255.35` → Qual Overlay `+0.0%` → News `+1.8%` = **`$259.95`**
- **Consensus Attribution:** More conservative than Street (-15.1% vs. $306.19) due to live DGS10=5.04% WACC (9.56%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.52x`, Rating `A-`, Target `$259.95` (`-7.2%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.54x`, Rating `A-`, Target `$226.16` (`-19.3%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.64x`, Rating `BBB+`, Target `$187.16` (`-33.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.59x`, Rating `A-`, Target `$202.76` (`-27.6%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `0.57x`, Rating `A-`, Target `$223.56` (`-20.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-25`, accession `0001193125-26-071575`)
- Revenue `$32,494.0M` | EBITDA `$6,696.0M` (`20.61%`) | FCF `$-188.0M` | Debt `$7,093.0M` | Cash `$3,640.0M` | Net Leverage `0.52x`

## 6. Provenance
- Model SHA-256: `ba460a47c05d63824d818461dc0d2b4e3b07dd791a209be02d9a8523faf977ad` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000073309.json
