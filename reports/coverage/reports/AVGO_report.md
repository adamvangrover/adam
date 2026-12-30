# Broadcom Inc. (AVGO) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Technology & AI | **SIC:** `3674` (Semiconductors & Related Devices) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$397.98` | **ADAM Target `[CALCULATED]`:** `$419.21` (`+5.3%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$502.07` (`47` analysts)
- **Target Range (Bear / Base / Bull):** `$326.98` / `$419.21` / `$519.82`
- **4-Model Credit Arbitration:** ADAM `AA+` vs. S&P `BBB+` / Moody's `Baa2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`2`, FRP=`1`, CICRA=`2`)
- **Model B (Altman Z''):** `25.83` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `8.37σ`, 1Y EDF `3.5 bps`, Implied `AA+`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `46.0 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`AA+`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `11.9%` (DGS10=`5.04%`, Beta=`1.57`) | Near Growth `24.0%` | Terminal g `3.5%`
- **Method Outputs:** 10Y DCF `$290.75` | Peer Comps (`19.51x`) `$269.38` | Fwd P/E `$691.24` | Reverse-DCF Implied FCF CAGR `31.1%`
- **Target Bridge:** Quant Intrinsic `$417.12` → Qual Overlay `+0.0%` → News `+0.5%` = **`$419.21`**
- **Consensus Attribution:** More conservative than Street (-16.5% vs. $502.07) due to live DGS10=5.04% WACC (11.9%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.55x`, Rating `AA+`, Target `$419.21` (`+5.3%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.57x`, Rating `AA+`, Target `$364.71` (`-8.4%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.68x`, Rating `AA`, Target `$301.83` (`-24.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.62x`, Rating `AA+`, Target `$326.98` (`-17.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-11-01` (filed `2026-12-16`, accession `0001730168-26-000094`)
- Revenue `$106,531.0M` | EBITDA `$55,411.0M` (`52.01%`) | FCF `$45,281.0M` | Debt `$58,827.0M` | Cash `$28,624.0M` | Net Leverage `0.55x`

## 6. Provenance
- Model SHA-256: `4f12b7f44cb0610257bdf22b4ea541cac080d6cf20ad1f82c0f29d8f6b5693d1` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001730168.json
