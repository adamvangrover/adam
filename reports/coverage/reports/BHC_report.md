# Bausch Health Companies Inc. (BHC) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Healthcare | **SIC:** `2834` (Pharmaceutical Preparations) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$8.58` | **ADAM Target `[CALCULATED]`:** `$6.42` (`-25.2%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$8.80` (`5` analysts)
- **Target Range (Bear / Base / Bull):** `$5.01` / `$6.42` / `$7.96`
- **4-Model Credit Arbitration:** ADAM `CCC-` vs. S&P `CCC` / Moody's `Caa2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`4`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `-0.04` (`DISTRESS`, Implied `B-`)
- **Model C (Merton / KMV):** Distance-to-Default `-1.27σ`, 1Y EDF `3400.0 bps`, Implied `CCC-`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `2204.0 bps` vs. Benchmark `1339.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `-2` → Altman `+0` → Qualitative `-2` → 8-K/News `+0` = **`CCC-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `10.54%` (DGS10=`5.04%`, Beta=`1.19`) | Near Growth `8.91%` | Terminal g `1.0%`
- **Method Outputs:** 10Y DCF `$0.00` | Peer Comps (`8.0x`) `$7.29` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$7.29` → Qual Overlay `-12.0%` → News `+0.0%` = **`$6.42`**
- **Consensus Attribution:** More conservative than Street (-27.0% vs. $8.80) due to live DGS10=5.04% WACC (10.54%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `6.01x`, Rating `CCC-`, Target `$6.42` (`-25.2%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `6.26x`, Rating `CCC-`, Target `$5.59` (`-34.8%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `7.51x`, Rating `CCC-`, Target `$4.62` (`-46.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `6.83x`, Rating `CCC-`, Target `$5.01` (`-41.6%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-19`, accession `0000885590-26-000023`)
- Revenue `$10,266.0M` | EBITDA `$3,021.0M` (`29.43%`) | FCF `$1,003.0M` | Debt `$20,637.0M` | Cash `$2,485.0M` | Net Leverage `6.01x`

## 6. Provenance
- Model SHA-256: `772ad98d476f4a0c01672e491e899c40ca43724ef6fed929e854d3b2e2f130ba` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000885590.json
