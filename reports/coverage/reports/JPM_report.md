# JPMORGAN CHASE & CO (JPM) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Financials & Alts | **SIC:** `6021` (National Commercial Banks) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$311.19` | **ADAM Target `[CALCULATED]`:** `$268.37` (`-13.8%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `n/a` (`0` analysts)
- **Target Range (Bear / Base / Bull):** `$209.33` / `$268.37` / `$332.78`
- **4-Model Credit Arbitration:** ADAM `AA+` vs. S&P `A` / Moody's `A1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`1`, FRP=`2`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`N/A_FINANCIAL`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `8.63σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `46.0 bps` vs. Benchmark `96.0 bps` | Covenant Gate `N/A_FINANCIAL`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`AA+`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `FINANCIALS_EXCESS_RETURN_PB_AND_FWD_PE` | WACC `7.59%` (DGS10=`5.04%`, Beta=`0.94`) | Near Growth `12.34%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$265.53` | Peer Comps (`13.5x`) `$268.53` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$267.03` → Qual Overlay `+0.0%` → News `+0.5%` = **`$268.37`**
- **Consensus Attribution:** No live Street target consensus available; standalone intrinsic model.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `AA+`, Target `$268.37` (`-13.8%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `AA+`, Target `$233.48` (`-25.0%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `AA`, Target `$193.23` (`-37.9%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `AA+`, Target `$209.33` (`-32.7%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-13`, accession `0001628280-26-008131`)
- Revenue `$182,447.0M` | EBITDA `$81,416.0M` (`44.62%`) | FCF `$-147,782.0M` | Debt `$460,160.0M` | Cash `$326,271.0M` | Net Leverage `1.64x`

## 6. Provenance
- Model SHA-256: `cb9599c25b2188882ff51a093a0cb5f7c9fa8e4d2342c2f72d7ab1933882a17e` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000019617.json
