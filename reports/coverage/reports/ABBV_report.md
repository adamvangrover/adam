# AbbVie Inc. (ABBV) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Health Care | **SIC:** `2834` (Pharmaceutical Preparations) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$294.00` | **ADAM Target `[CALCULATED]`:** `$212.16` (`-27.8%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$318.64` (`28` analysts)
- **Target Range (Bear / Base / Bull):** `$165.48` / `$212.16` / `$263.08`
- **4-Model Credit Arbitration:** ADAM `AA+` vs. S&P `A-` / Moody's `A3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA-` (BRP=`2`, FRP=`2`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `46.0 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA-` → Merton `+1` → Altman `+0` → Cyclical `+1` → Secular `+0` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AA+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.87%` (DGS10=`5.04%`, Beta=`0.7`) | Near Growth `6.02%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$199.28` | Peer Comps (`12.22x`) `$202.80` | Fwd P/E `$228.09` | Reverse-DCF Implied FCF CAGR `13.0%`
- **Target Bridge:** Quant Intrinsic `$210.06` → Qual Overlay `+0.0%` → News `+1.0%` = **`$212.16`**
- **Consensus Attribution:** More conservative than Street (-33.4% vs. $318.64) due to live DGS10=5.04% WACC (7.87%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `1.7x`, Rating `AA+`, Target `$212.16` (`-27.8%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `1.77x`, Rating `AA+`, Target `$184.58` (`-37.2%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `2.13x`, Rating `AA`, Target `$152.76` (`-48.0%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `1.93x`, Rating `AA+`, Target `$165.48` (`-43.7%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `1.89x`, Rating `AA+`, Target `$182.46` (`-37.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-20`, accession `0001551152-26-000008`)
- Revenue `$61,160.0M` | EBITDA `$31,851.0M` (`52.08%`) | FCF `$17,816.0M` | Debt `$64,997.0M` | Cash `$10,802.0M` | Net Leverage `1.7x`

## 6. Provenance
- Model SHA-256: `5e99403e0a807456aa896b79d9325829869eacb5d8c9aa7fb0345925aac6efe9` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001551152.json
