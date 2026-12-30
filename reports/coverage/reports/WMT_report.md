# Walmart Inc. (WMT) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Consumer & Retail | **SIC:** `5331` (Retail-Variety Stores) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$124.61` | **ADAM Target `[CALCULATED]`:** `$53.62` (`-57.0%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$136.52` (`42` analysts)
- **Target Range (Bear / Base / Bull):** `$41.82` / `$53.62` / `$66.49`
- **4-Model Credit Arbitration:** ADAM `A+` vs. S&P `AA` / Moody's `Aa2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A-` (BRP=`3`, FRP=`2`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `48.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `A-` → Merton `+1` → Altman `+0` → Qualitative `+1` → 8-K/News `+0` = **`A+`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.69%` (DGS10=`5.04%`, Beta=`0.65`) | Near Growth `5.22%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$34.03` | Peer Comps (`13.45x`) `$69.97` | Fwd P/E `$49.92` | Reverse-DCF Implied FCF CAGR `29.0%`
- **Target Bridge:** Quant Intrinsic `$51.31` → Qual Overlay `+5.0%` → News `-0.5%` = **`$53.62`**
- **Consensus Attribution:** More conservative than Street (-60.7% vs. $136.52) due to live DGS10=5.04% WACC (7.69%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `1.57x`, Rating `A+`, Target `$53.62` (`-57.0%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `1.63x`, Rating `A+`, Target `$46.65` (`-62.6%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `1.96x`, Rating `A`, Target `$38.61` (`-69.0%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `1.78x`, Rating `A+`, Target `$41.82` (`-66.4%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-01-31` (filed `2026-03-13`, accession `0000104169-26-000055`)
- Revenue `$706,413.0M` | EBITDA `$44,028.0M` (`6.23%`) | FCF `$14,923.0M` | Debt `$82,534.0M` | Cash `$13,432.0M` | Net Leverage `1.57x`

## 6. Provenance
- Model SHA-256: `24af31c2d3ff84714e9936663512ac5c951cd7d243265e72ccc48885e6fe1b1b` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000104169.json
