# ELI LILLY AND COMPANY (LLY) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Health Care | **SIC:** `2834` (Pharmaceutical Preparations) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$1346.69` | **ADAM Target `[CALCULATED]`:** `$1286.25` (`-4.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$1,531.43` (`30` analysts)
- **Target Range (Bear / Base / Bull):** `$1003.28` / `$1286.25` / `$1594.95`
- **4-Model Credit Arbitration:** ADAM `AAA` vs. S&P `A+` / Moody's `A1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`1`, FRP=`2`, CICRA=`1`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `45.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Cyclical `+1` → Secular `+0` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AAA`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.07%` (DGS10=`5.04%`, Beta=`0.7`) | Near Growth `24.0%` | Terminal g `3.5%`
- **Method Outputs:** 10Y DCF `$1,126.39` | Peer Comps (`19.7x`) `$1,212.26` | Fwd P/E `$1,153.43` | Reverse-DCF Implied FCF CAGR `27.7%`
- **Target Bridge:** Quant Intrinsic `$1164.03` → Qual Overlay `+10.0%` → News `+0.5%` = **`$1286.25`**
- **Consensus Attribution:** More conservative than Street (-16.0% vs. $1531.43) due to live DGS10=5.04% WACC (8.07%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.81x`, Rating `AAA`, Target `$1286.25` (`-4.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.84x`, Rating `AAA`, Target `$1119.04` (`-16.9%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `1.01x`, Rating `AA+`, Target `$926.10` (`-31.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.92x`, Rating `AAA`, Target `$1003.28` (`-25.5%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `0.9x`, Rating `AAA`, Target `$1106.17` (`-17.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-12`, accession `0000059478-26-000013`)
- Revenue `$65,179.0M` | EBITDA `$46,489.0M` (`71.33%`) | FCF `$16,813.0M` | Debt `$42,503.0M` | Cash `$5,006.6M` | Net Leverage `0.81x`

## 6. Provenance
- Model SHA-256: `9183a88fdf52fa1fd5b6f3cab87b770ab06e28740678da5eefa2f1cd7cc83c54` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000059478.json
