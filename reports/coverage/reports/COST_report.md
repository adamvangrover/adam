# COSTCO WHOLESALE CORP /NEW (COST) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Consumer & Retail | **SIC:** `5331` (Retail-Variety Stores) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$1056.83` | **ADAM Target `[CALCULATED]`:** `$679.52` (`-35.7%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$1,119.47` (`36` analysts)
- **Target Range (Bear / Base / Bull):** `$530.03` / `$679.52` / `$842.60`
- **4-Model Credit Arbitration:** ADAM `AA-` vs. S&P `AA` / Moody's `Aa2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A` (BRP=`3`, FRP=`1`, CICRA=`2`)
- **Model B (Altman Z''):** `7.59` (`SAFE`, Implied `AA`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `47.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `A` → Merton `+1` → Altman `+0` → Qualitative `+1` → 8-K/News `+0` = **`AA-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.58%` (DGS10=`5.04%`, Beta=`0.8`) | Near Growth `10.18%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `$596.15` | Peer Comps (`19.3x`) `$726.45` | Fwd P/E `$556.28` | Reverse-DCF Implied FCF CAGR `22.8%`
- **Target Bridge:** Quant Intrinsic `$626.29` → Qual Overlay `+8.0%` → News `+0.5%` = **`$679.52`**
- **Consensus Attribution:** More conservative than Street (-39.3% vs. $1119.47) due to live DGS10=5.04% WACC (8.58%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `-1.19x`, Rating `AA-`, Target `$679.52` (`-35.7%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `-1.24x`, Rating `AA-`, Target `$591.18` (`-44.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `-1.48x`, Rating `A+`, Target `$489.25` (`-53.7%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `-1.35x`, Rating `AA-`, Target `$530.03` (`-49.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-08-30` (filed `2026-10-07`, accession `0000909832-26-000093`)
- Revenue `$303,154.0M` | EBITDA `$14,359.0M` (`4.74%`) | FCF `$9,382.0M` | Debt `$6,161.0M` | Cash `$23,198.0M` | Net Leverage `-1.19x`

## 6. Provenance
- Model SHA-256: `cf54743af97e96c4ca5da55f97fc1d7ca61b5e2180abd0c3743252694cd28d54` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000909832.json
