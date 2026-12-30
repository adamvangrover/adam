# THE BOEING COMPANY (BA) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Energy & Industrials | **SIC:** `3721` (Aircraft) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$160.87` | **ADAM Target `[CALCULATED]`:** `$26.28` (`-83.7%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$229.75` (`28` analysts)
- **Target Range (Bear / Base / Bull):** `$20.50` / `$26.28` / `$32.59`
- **4-Model Credit Arbitration:** ADAM `B-` vs. S&P `BBB-` / Moody's `Baa3` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`4`, FRP=`6`, CICRA=`3`)
- **Model B (Altman Z''):** `1.89` (`GREY`, Implied `BB-`)
- **Model C (Merton / KMV):** Distance-to-Default `6.02σ`, 1Y EDF `12.0 bps`, Implied `A+`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `698.4 bps` vs. Benchmark `393.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `+1` → Altman `+0` → Qualitative `-2` → 8-K/News `+0` = **`B-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `9.15%` (DGS10=`5.04%`, Beta=`1.21`) | Near Growth `-2.93%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$0.00` | Peer Comps (`12.0x`) `$0.00` | Fwd P/E `$28.56` | Reverse-DCF Implied FCF CAGR `55.0%`
- **Target Bridge:** Quant Intrinsic `$28.56` → Qual Overlay `-8.0%` → News `+0.0%` = **`$26.28`**
- **Consensus Attribution:** More conservative than Street (-88.6% vs. $229.75) due to live DGS10=5.04% WACC (9.15%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `16.59x`, Rating `B-`, Target `$26.28` (`-83.7%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `17.28x`, Rating `CCC`, Target `$22.86` (`-85.8%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `20.74x`, Rating `CCC`, Target `$18.92` (`-88.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `18.86x`, Rating `CCC`, Target `$20.50` (`-87.3%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-01-30`, accession `0001628280-26-004357`)
- Revenue `$89,463.0M` | EBITDA `$2,012.0M` (`2.25%`) | FCF `$-1,877.0M` | Debt `$54,098.0M` | Cash `$20,714.0M` | Net Leverage `16.59x`

## 6. Provenance
- Model SHA-256: `afc7a9ecd76185497d24718b94f9376544d3f6d03f0c867c7471faa5c58a71c4` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000012927.json
