# Broadcom Inc. (AVGO) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Information Technology | **SIC:** `3674` (Semiconductors & Related Devices) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$395.58` | **ADAM Target `[CALCULATED]`:** `$433.05` (`+9.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$502.07` (`47` analysts)
- **Target Range (Bear / Base / Bull):** `$337.78` / `$433.05` / `$536.98`
- **4-Model Credit Arbitration:** ADAM `AAA` vs. S&P `BBB+` / Moody's `Baa2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`2`, FRP=`1`, CICRA=`2`)
- **Model B (Altman Z''):** `25.7` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `8.38σ`, 1Y EDF `3.5 bps`, Implied `AA+`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `45.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AAA`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `11.9%` (DGS10=`5.04%`, Beta=`1.57`) | Near Growth `24.0%` | Terminal g `3.5%`
- **Method Outputs:** 10Y DCF `$290.75` | Peer Comps (`20.48x`) `$283.09` | Fwd P/E `$725.30` | Reverse-DCF Implied FCF CAGR `31.0%`
- **Target Bridge:** Quant Intrinsic `$433.05` → Qual Overlay `+0.0%` → News `+0.0%` = **`$433.05`**
- **Consensus Attribution:** Aligned with Street consensus (-13.7% vs. mean $502.07).

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.55x`, Rating `AAA`, Target `$433.05` (`+9.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.57x`, Rating `AAA`, Target `$376.75` (`-4.8%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.68x`, Rating `AA+`, Target `$311.80` (`-21.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.62x`, Rating `AAA`, Target `$337.78` (`-14.6%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `0.66x`, Rating `AA+`, Target `$329.12` (`-16.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-11-01` (filed `2026-12-16`, accession `0001730168-26-000094`)
- Revenue `$106,531.0M` | EBITDA `$55,411.0M` (`52.01%`) | FCF `$45,281.0M` | Debt `$58,827.0M` | Cash `$28,624.0M` | Net Leverage `0.55x`

## 6. Provenance
- Model SHA-256: `69cafe31f185bf73c422277463fc6220e6ec12007fa418c203fd8279395b215a` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001730168.json
