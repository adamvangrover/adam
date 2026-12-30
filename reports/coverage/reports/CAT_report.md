# CATERPILLAR INC (CAT) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Energy & Industrials | **SIC:** `3531` (Construction Machinery & Equip) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED_CAPTIVE_FINANCE`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$584.00` | **ADAM Target `[CALCULATED]`:** `$382.33` (`-34.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$774.76` (`26` analysts)
- **Target Range (Bear / Base / Bull):** `$298.22` / `$382.33` / `$474.09`
- **4-Model Credit Arbitration:** ADAM `AA+` vs. S&P `A` / Moody's `A2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`2`, FRP=`1`, CICRA=`3`)
- **Model B (Altman Z''):** `7.28` (`SAFE`, Implied `AA`)
- **Model C (Merton / KMV):** Distance-to-Default `6.37σ`, 1Y EDF `8.0 bps`, Implied `AA-`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `46.0 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`AA+`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `11.26%` (DGS10=`5.04%`, Beta=`1.44`) | Near Growth `10.84%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$332.29` | Peer Comps (`11.68x`) `$375.48` | Fwd P/E `$432.37` | Reverse-DCF Implied FCF CAGR `23.3%`
- **Target Bridge:** Quant Intrinsic `$380.05` → Qual Overlay `+0.0%` → News `+0.6%` = **`$382.33`**
- **Consensus Attribution:** More conservative than Street (-50.7% vs. $774.76) due to live DGS10=5.04% WACC (11.26%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.14x`, Rating `AA+`, Target `$382.33` (`-34.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.14x`, Rating `AA+`, Target `$332.63` (`-43.0%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.17x`, Rating `AA`, Target `$275.28` (`-52.9%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.16x`, Rating `AA+`, Target `$298.22` (`-48.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-13`, accession `0000018230-26-000008`)
- Revenue `$67,589.0M` | EBITDA `$13,413.0M` (`19.84%`) | FCF `$8,918.0M` | Debt `$10,138.8M` | Cash `$8,307.0M` | Net Leverage `0.14x`

## 6. Provenance
- Model SHA-256: `1af9eb50e999d60b546c4cb37119e5e1352180aec19b2aa07fcac3d3ad97b01b` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000018230.json
