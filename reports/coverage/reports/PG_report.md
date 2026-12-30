# PROCTER & GAMBLE Co (PG) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Staples | **SIC:** `2840` (Soap, Detergents, Cleang Preparations, Perfumes, Cosmetics) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$174.63` | **ADAM Target `[CALCULATED]`:** `$148.85` (`-14.8%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$181.48` (`23` analysts)
- **Target Range (Bear / Base / Bull):** `$116.10` / `$148.85` / `$184.57`
- **4-Model Credit Arbitration:** ADAM `AAA` vs. S&P `AA-` / Moody's `Aa3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`1`, FRP=`2`, CICRA=`1`)
- **Model B (Altman Z''):** `9.22` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `45.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Cyclical `+1` → Secular `+0` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AAA`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.26%` (DGS10=`5.04%`, Beta=`0.55`) | Near Growth `3.0%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$134.24` | Peer Comps (`16.74x`) `$160.25` | Fwd P/E `$143.29` | Reverse-DCF Implied FCF CAGR `7.8%`
- **Target Bridge:** Quant Intrinsic `$145.93` → Qual Overlay `+0.0%` → News `+2.0%` = **`$148.85`**
- **Consensus Attribution:** More conservative than Street (-18.0% vs. $181.48) due to live DGS10=5.04% WACC (7.26%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `1.03x`, Rating `AAA`, Target `$148.85` (`-14.8%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `1.07x`, Rating `AAA`, Target `$129.50` (`-25.8%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `1.29x`, Rating `AA+`, Target `$107.17` (`-38.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `1.17x`, Rating `AAA`, Target `$116.10` (`-33.5%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `1.07x`, Rating `AAA`, Target `$138.43` (`-20.7%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-06-30` (filed `2026-08-04`, accession `0000080424-26-000103`)
- Revenue `$87,032.0M` | EBITDA `$22,908.0M` (`26.32%`) | FCF `$15,147.0M` | Debt `$38,925.0M` | Cash `$15,365.0M` | Net Leverage `1.03x`

## 6. Provenance
- Model SHA-256: `41f26fcf6f78d73ed1c865ff052dbf39cd66f97415fc9a646310ec483ffdd38c` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000080424.json
