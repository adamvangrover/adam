# Apple Inc. (AAPL) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Information Technology | **SIC:** `3571` (Electronic Computers) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$339.94` | **ADAM Target `[CALCULATED]`:** `$275.60` (`-18.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$350.33` (`38` analysts)
- **Target Range (Bear / Base / Bull):** `$214.97` / `$275.60` / `$341.74`
- **4-Model Credit Arbitration:** ADAM `AAA` vs. S&P `AA+` / Moody's `Aaa` (`IN_LINE_WITH_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AAA` (BRP=`1`, FRP=`1`, CICRA=`2`)
- **Model B (Altman Z''):** `20.54` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `45.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AAA` → Merton `+0` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AAA`** (Confidence: `HIGH`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.85%` (DGS10=`5.04%`, Beta=`0.86`) | Near Growth `9.7%` | Terminal g `3.2%`
- **Method Outputs:** 10Y DCF `$234.68` | Peer Comps (`21.78x`) `$280.47` | Fwd P/E `$264.86` | Reverse-DCF Implied FCF CAGR `17.4%`
- **Target Bridge:** Quant Intrinsic `$260.00` → Qual Overlay `+6.0%` → News `+0.0%` = **`$275.60`**
- **Consensus Attribution:** More conservative than Street (-21.3% vs. $350.33) due to live DGS10=5.04% WACC (8.85%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.12x`, Rating `AAA`, Target `$275.60` (`-18.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.13x`, Rating `AAA`, Target `$239.77` (`-29.5%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.16x`, Rating `AA+`, Target `$198.43` (`-41.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.14x`, Rating `AAA`, Target `$214.97` (`-36.8%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `0.15x`, Rating `AA+`, Target `$209.46` (`-38.4%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-09-26` (filed `2026-11-03`, accession `0000320193-26-000026`)
- Revenue `$478,834.0M` | EBITDA `$171,486.0M` (`35.81%`) | FCF `$136,056.0M` | Debt `$78,114.0M` | Cash `$56,722.0M` | Net Leverage `0.12x`

## 6. Provenance
- Model SHA-256: `994070a84301f616d38d2bcf171eb31bddae1a264177cd106960100305da8b2d` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json
