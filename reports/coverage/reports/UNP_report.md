# UNION PACIFIC CORP (UNP) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Industrials | **SIC:** `4011` (Railroads, Line-Haul Operating) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$292.52` | **ADAM Target `[CALCULATED]`:** `$243.39` (`-16.8%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$332.75` (`24` analysts)
- **Target Range (Bear / Base / Bull):** `$189.84` / `$243.39` / `$301.80`
- **4-Model Credit Arbitration:** ADAM `AA-` vs. S&P `A-` / Moody's `A3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A` (BRP=`2`, FRP=`3`, CICRA=`2`)
- **Model B (Altman Z''):** `7.87` (`SAFE`, Implied `AA`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `47.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `A` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AA-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.38%` (DGS10=`5.04%`, Beta=`0.62`) | Near Growth `7.41%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$199.80` | Peer Comps (`14.82x`) `$279.94` | Fwd P/E `$246.79` | Reverse-DCF Implied FCF CAGR `13.8%`
- **Target Bridge:** Quant Intrinsic `$242.18` → Qual Overlay `+0.0%` → News `+0.5%` = **`$243.39`**
- **Consensus Attribution:** More conservative than Street (-26.9% vs. $332.75) due to live DGS10=5.04% WACC (7.38%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `2.4x`, Rating `AA-`, Target `$243.39` (`-16.8%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `2.5x`, Rating `AA-`, Target `$211.75` (`-27.6%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `3.01x`, Rating `A+`, Target `$175.24` (`-40.1%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `2.73x`, Rating `AA-`, Target `$189.84` (`-35.1%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `2.5x`, Rating `AA-`, Target `$226.35` (`-22.6%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-06`, accession `0000100885-26-000037`)
- Revenue `$24,510.0M` | EBITDA `$12,311.0M` (`50.23%`) | FCF `$5,499.0M` | Debt `$31,814.0M` | Cash `$2,211.0M` | Net Leverage `2.4x`

## 6. Provenance
- Model SHA-256: `2a10a17c78a50f4f1dfe3ae14b99383f4b3b1fe71116200e5ac019d8c1c8ac51` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000100885.json
