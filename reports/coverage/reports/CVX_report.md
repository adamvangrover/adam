# Chevron Corp (CVX) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Energy & Industrials | **SIC:** `2911` (Petroleum Refining) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$215.13` | **ADAM Target `[CALCULATED]`:** `$175.53` (`-18.4%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$241.52` (`25` analysts)
- **Target Range (Bear / Base / Bull):** `$136.91` / `$175.53` / `$217.66`
- **4-Model Credit Arbitration:** ADAM `AA+` vs. S&P `AA-` / Moody's `Aa2` (`CONSTRUCTIVE_VS_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`2`, FRP=`1`, CICRA=`3`)
- **Model B (Altman Z''):** `6.11` (`SAFE`, Implied `BBB+`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `46.0 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`AA+`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.94%` (DGS10=`5.04%`, Beta=`0.95`) | Near Growth `13.47%` | Terminal g `2.0%`
- **Method Outputs:** 10Y DCF `$207.84` | Peer Comps (`7.78x`) `$170.73` | Fwd P/E `$145.41` | Reverse-DCF Implied FCF CAGR `14.2%`
- **Target Bridge:** Quant Intrinsic `$174.66` → Qual Overlay `+0.0%` → News `+0.5%` = **`$175.53`**
- **Consensus Attribution:** More conservative than Street (-27.3% vs. $241.52) due to live DGS10=5.04% WACC (8.94%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.47x`, Rating `AA+`, Target `$175.53` (`-18.4%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.49x`, Rating `AA+`, Target `$152.71` (`-29.0%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.59x`, Rating `AA`, Target `$126.38` (`-41.3%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.54x`, Rating `AA+`, Target `$136.91` (`-36.4%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-24`, accession `0000093410-26-000078`)
- Revenue `$184,432.0M` | EBITDA `$39,875.0M` (`21.62%`) | FCF `$16,592.0M` | Debt `$32,803.0M` | Cash `$13,919.0M` | Net Leverage `0.47x`

## 6. Provenance
- Model SHA-256: `a56ddc78e99ee2878089b95e5f792d90a19d408cd507631a90076ab03c45a7fb` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000093410.json
