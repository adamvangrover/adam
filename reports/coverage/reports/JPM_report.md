# JPMORGAN CHASE & CO (JPM) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Financials | **SIC:** `6021` (National Commercial Banks) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$308.79` | **ADAM Target `[CALCULATED]`:** `$320.88` (`+3.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$369.96` (`24` analysts)
- **Target Range (Bear / Base / Bull):** `$250.29` / `$320.88` / `$397.89`
- **4-Model Credit Arbitration:** ADAM `AA+` vs. S&P `A` / Moody's `A1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`1`, FRP=`2`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`N/A_FINANCIAL`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `6.43σ`, 1Y EDF `8.0 bps`, Implied `AA-`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `46.0 bps` vs. Benchmark `96.0 bps` | Covenant Gate `N/A_FINANCIAL`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`AA+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `FINANCIALS_EXCESS_RETURN_PB_AND_FWD_PE` | WACC `6.5%` (DGS10=`5.04%`, Beta=`0.94`) | Near Growth `11.27%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$321.30` | Peer Comps (`12.5x`) `$268.53` | Fwd P/E `$368.01` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$319.28` → Qual Overlay `+0.0%` → News `+0.5%` = **`$320.88`**
- **Consensus Attribution:** Aligned with Street consensus (-13.3% vs. mean $369.96).

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `AA+`, Target `$320.88` (`+3.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `AA+`, Target `$279.17` (`-9.6%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `AA`, Target `$231.03` (`-25.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `AA+`, Target `$250.29` (`-18.9%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `Nonex`, Rating `AA+`, Target `$298.42` (`-3.4%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-13`, accession `0001628280-26-008131`)
- Revenue `$182,447.0M` | EBITDA `$81,416.0M` (`44.62%`) | FCF `$-147,782.0M` | Debt `$1,335,692.0M` | Cash `$1,591,951.0M` | Net Leverage `-3.15x`

## 6. Provenance
- Model SHA-256: `2200640bdc7146f36b2629473ab2d71586162a81e33e3775564c334f773b2bc5` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000019617.json
