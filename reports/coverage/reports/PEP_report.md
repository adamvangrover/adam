# PEPSICO INC (PEP) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Staples | **SIC:** `2080` (Beverages) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$140.29` | **ADAM Target `[CALCULATED]`:** `$138.83` (`-1.0%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$141.55` (`22` analysts)
- **Target Range (Bear / Base / Bull):** `$108.29` / `$138.83` / `$172.15`
- **4-Model Credit Arbitration:** ADAM `AA+` vs. S&P `A+` / Moody's `A1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA-` (BRP=`1`, FRP=`3`, CICRA=`1`)
- **Model B (Altman Z''):** `5.01` (`SAFE`, Implied `BBB`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `46.0 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA-` → Merton `+1` → Altman `+0` → Cyclical `+1` → Secular `+0` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AA+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.08%` (DGS10=`5.04%`, Beta=`0.6`) | Near Growth `4.21%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$107.81` | Peer Comps (`15.44x`) `$146.63` | Fwd P/E `$151.88` | Reverse-DCF Implied FCF CAGR `8.4%`
- **Target Bridge:** Quant Intrinsic `$135.44` → Qual Overlay `+0.0%` → News `+2.5%` = **`$138.83`**
- **Consensus Attribution:** Aligned with Street consensus (-1.9% vs. mean $141.55).

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `2.72x`, Rating `AA+`, Target `$138.83` (`-1.0%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `2.84x`, Rating `AA+`, Target `$120.78` (`-13.9%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `3.4x`, Rating `AA`, Target `$99.96` (`-28.7%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `3.1x`, Rating `AA+`, Target `$108.29` (`-22.8%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `2.84x`, Rating `AA+`, Target `$129.11` (`-8.0%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-27` (filed `2026-02-03`, accession `0000077476-26-000007`)
- Revenue `$93,925.0M` | EBITDA `$14,949.0M` (`15.92%`) | FCF `$7,672.0M` | Debt `$51,881.0M` | Cash `$11,163.0M` | Net Leverage `2.72x`

## 6. Provenance
- Model SHA-256: `360232ecb4dd7ae4ebd7a4ffb7273b9315e02a853cf2fc35caf03099d4c3eaca` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000077476.json
