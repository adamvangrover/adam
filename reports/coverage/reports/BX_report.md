# Blackstone Inc. (BX) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Financials & Alts | **SIC:** `6282` (Investment Advice) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$115.26` | **ADAM Target `[CALCULATED]`:** `$61.96` (`-46.2%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `n/a` (`0` analysts)
- **Target Range (Bear / Base / Bull):** `$48.33` / `$61.96` / `$76.83`
- **4-Model Credit Arbitration:** ADAM `AA-` vs. S&P `A+` / Moody's `A1` (`IN_LINE_WITH_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA-` (BRP=`2`, FRP=`2`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`N/A_FINANCIAL`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `7.12σ`, 1Y EDF `5.5 bps`, Implied `AA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `47.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `N/A_FINANCIAL`
- **Rating Bridge:** `AA-` → Merton `+0` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`AA-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `FINANCIALS_EXCESS_RETURN_PB_AND_FWD_PE` | WACC `10.19%` (DGS10=`5.04%`, Beta=`1.32`) | Near Growth `19.27%` | Terminal g `3.5%`
- **Method Outputs:** 10Y DCF `$41.69` | Peer Comps (`18.38x`) `$80.39` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$61.04` → Qual Overlay `+0.0%` → News `+1.5%` = **`$61.96`**
- **Consensus Attribution:** No live Street target consensus available; standalone intrinsic model.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `AA-`, Target `$61.96` (`-46.2%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `AA-`, Target `$53.91` (`-53.2%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `A+`, Target `$44.61` (`-61.3%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `AA-`, Target `$48.33` (`-58.1%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-27`, accession `0001193125-26-082531`)
- Revenue `$14,450.3M` | EBITDA `$7,269.6M` (`50.31%`) | FCF `$4,547.5M` | Debt `$13,521.9M` | Cash `$3,037.5M` | Net Leverage `1.44x`

## 6. Provenance
- Model SHA-256: `68ee9e76a198a801fd253d41a0e8436c193db67b81419b588e6c3fd172e5e378` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001393818.json
