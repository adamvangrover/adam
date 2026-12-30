# Philip Morris International Inc. (PM) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Staples | **SIC:** `2111` (Cigarettes) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$185.60` | **ADAM Target `[CALCULATED]`:** `$152.31` (`-17.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$212.50` (`16` analysts)
- **Target Range (Bear / Base / Bull):** `$118.80` / `$152.31` / `$188.86`
- **4-Model Credit Arbitration:** ADAM `AA-` vs. S&P `A-` / Moody's `A2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A` (BRP=`2`, FRP=`3`, CICRA=`2`)
- **Model B (Altman Z''):** `7.54` (`SAFE`, Implied `AA`)
- **Model C (Merton / KMV):** Distance-to-Default `9.73σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `47.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `A` → Merton `+1` → Altman `+0` → Cyclical `+1` → Secular `+0` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AA-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.76%` (DGS10=`5.04%`, Beta=`0.7`) | Near Growth `7.03%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$143.11` | Peer Comps (`15.11x`) `$150.63` | Fwd P/E `$156.43` | Reverse-DCF Implied FCF CAGR `11.6%`
- **Target Bridge:** Quant Intrinsic `$150.06` → Qual Overlay `+0.0%` → News `+1.5%` = **`$152.31`**
- **Consensus Attribution:** More conservative than Street (-28.3% vs. $212.50) due to live DGS10=5.04% WACC (7.76%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `2.27x`, Rating `AA-`, Target `$152.31` (`-17.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `2.37x`, Rating `AA-`, Target `$132.51` (`-28.6%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `2.84x`, Rating `A+`, Target `$109.66` (`-40.9%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `2.58x`, Rating `AA-`, Target `$118.80` (`-36.0%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `2.37x`, Rating `AA-`, Target `$141.65` (`-23.7%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-06`, accession `0001628280-26-005939`)
- Revenue `$40,648.0M` | EBITDA `$16,888.0M` (`41.55%`) | FCF `$10,664.0M` | Debt `$45,037.0M` | Cash `$6,683.0M` | Net Leverage `2.27x`

## 6. Provenance
- Model SHA-256: `61d6703550519a5c5da160430b04972e1cf20e0b3b8b634b50dd4f63148b7108` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001413329.json
