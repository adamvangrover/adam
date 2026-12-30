# OCCIDENTAL PETROLEUM CORPORATION (OXY) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Energy | **SIC:** `1311` (Crude Petroleum & Natural Gas) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$52.95` | **ADAM Target `[CALCULATED]`:** `$50.11` (`-5.4%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$69.54` (`28` analysts)
- **Target Range (Bear / Base / Bull):** `$39.09` / `$50.11` / `$62.14`
- **4-Model Credit Arbitration:** ADAM `BBB-` vs. S&P `BB+` / Moody's `Baa3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB-` (BRP=`4`, FRP=`2`, CICRA=`4`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `6.99σ`, 1Y EDF `5.5 bps`, Implied `AA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `71.2 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB-` → Merton `+1` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+0` → Qualitative `-1` → 8-K/News `+0` = **`BBB-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `9.76%` (DGS10=`5.04%`, Beta=`1.25`) | Near Growth `1.56%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `$42.65` | Peer Comps (`6.59x`) `$63.41` | Fwd P/E `$41.33` | Reverse-DCF Implied FCF CAGR `5.4%`
- **Target Bridge:** Quant Intrinsic `$49.13` → Qual Overlay `+2.0%` → News `+0.0%` = **`$50.11`**
- **Consensus Attribution:** More conservative than Street (-27.9% vs. $69.54) due to live DGS10=5.04% WACC (9.76%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.75x`, Rating `BBB-`, Target `$50.11` (`-5.4%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.78x`, Rating `BBB-`, Target `$43.60` (`-17.7%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.93x`, Rating `BB+`, Target `$36.08` (`-31.9%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.85x`, Rating `BBB-`, Target `$39.09` (`-26.2%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `0.91x`, Rating `BB+`, Target `$38.08` (`-28.1%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-18`, accession `0001628280-26-009059`)
- Revenue `$21,569.0M` | EBITDA `$10,661.0M` (`49.43%`) | FCF `$4,105.0M` | Debt `$11,830.0M` | Cash `$3,884.0M` | Net Leverage `0.75x`

## 6. Provenance
- Model SHA-256: `37b351d29fbb365554037701413cd7ebb321d8102aba3715f6bc054eb79526d7` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000797468.json
