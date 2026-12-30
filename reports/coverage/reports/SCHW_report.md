# SCHWAB CHARLES CORP (SCHW) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Financials | **SIC:** `6211` (Security Brokers, Dealers & Flotation Companies) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$93.56` | **ADAM Target `[CALCULATED]`:** `$96.69` (`+3.4%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$116.09` (`22` analysts)
- **Target Range (Bear / Base / Bull):** `$75.42` / `$96.69` / `$119.90`
- **4-Model Credit Arbitration:** ADAM `AA-` vs. S&P `A-` / Moody's `A2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA-` (BRP=`2`, FRP=`2`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`N/A_FINANCIAL`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `7.79σ`, 1Y EDF `3.5 bps`, Implied `AA+`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `47.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `N/A_FINANCIAL`
- **Rating Bridge:** `AA-` → Merton `+0` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`AA-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `FINANCIALS_EXCESS_RETURN_PB_AND_FWD_PE` | WACC `7.36%` (DGS10=`5.04%`, Beta=`0.77`) | Near Growth `10.87%` | Terminal g `2.8%`
- **Method Outputs:** 10Y DCF `$95.68` | Peer Comps (`13.47x`) `$71.80` | Fwd P/E `$119.72` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$95.73` → Qual Overlay `+0.0%` → News `+1.0%` = **`$96.69`**
- **Consensus Attribution:** More conservative than Street (-16.7% vs. $116.09) due to live DGS10=5.04% WACC (7.36%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `AA-`, Target `$96.69` (`+3.3%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `AA-`, Target `$84.12` (`-10.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `A+`, Target `$69.62` (`-25.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `AA-`, Target `$75.42` (`-19.4%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `Nonex`, Rating `AA-`, Target `$89.92` (`-3.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-25`, accession `0000316709-26-000009`)
- Revenue `$23,921.0M` | EBITDA `$12,263.0M` (`51.26%`) | FCF `$8,763.0M` | Debt `$77,586.0M` | Cash `$96,704.0M` | Net Leverage `-1.56x`

## 6. Provenance
- Model SHA-256: `3689e12694afcca81adb8213e0719fb1d3e1263f9684257d60695f9c7b848472` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000316709.json
