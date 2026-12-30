# COSTCO WHOLESALE CORP /NEW (COST) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Staples | **SIC:** `5331` (Retail-Variety Stores) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$1051.07` | **ADAM Target `[CALCULATED]`:** `$730.03` (`-30.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$1,119.47` (`36` analysts)
- **Target Range (Bear / Base / Bull):** `$569.42` / `$730.03` / `$905.24`
- **4-Model Credit Arbitration:** ADAM `AA-` vs. S&P `AA` / Moody's `Aa2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A` (BRP=`3`, FRP=`1`, CICRA=`2`)
- **Model B (Altman Z''):** `7.55` (`SAFE`, Implied `AA`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `47.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `A` → Merton `+1` → Altman `+0` → Cyclical `+1` → Secular `+0` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AA-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.58%` (DGS10=`5.04%`, Beta=`0.8`) | Near Growth `10.18%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `$596.15` | Peer Comps (`21.61x`) `$808.80` | Fwd P/E `$622.89` | Reverse-DCF Implied FCF CAGR `22.7%`
- **Target Bridge:** Quant Intrinsic `$675.95` → Qual Overlay `+8.0%` → News `+0.0%` = **`$730.03`**
- **Consensus Attribution:** More conservative than Street (-34.8% vs. $1119.47) due to live DGS10=5.04% WACC (8.58%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `-1.19x`, Rating `AA-`, Target `$730.03` (`-30.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `-1.24x`, Rating `AA-`, Target `$635.13` (`-39.6%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `-1.48x`, Rating `A+`, Target `$525.62` (`-50.0%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `-1.35x`, Rating `AA-`, Target `$569.42` (`-45.8%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `-1.32x`, Rating `AA-`, Target `$627.83` (`-40.3%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-08-30` (filed `2026-10-07`, accession `0000909832-26-000093`)
- Revenue `$303,154.0M` | EBITDA `$14,359.0M` (`4.74%`) | FCF `$9,382.0M` | Debt `$6,161.0M` | Cash `$23,198.0M` | Net Leverage `-1.19x`

## 6. Provenance
- Model SHA-256: `6a7c7d9f2aa817f958d99f1f5c74f0ad14df9e6dfffe18c39cd0e856a3b4efa4` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000909832.json
