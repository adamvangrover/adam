# BLACKROCK FINANCE, INC. (BLK) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Financials | **SIC:** `6211` (Security Brokers, Dealers & Flotation Companies) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$1126.63` | **ADAM Target `[CALCULATED]`:** `$711.79` (`-36.8%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$1,372.78` (`18` analysts)
- **Target Range (Bear / Base / Bull):** `$555.20` / `$711.79` / `$882.62`
- **4-Model Credit Arbitration:** ADAM `A+` vs. S&P `AA-` / Moody's `Aa3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A` (BRP=`2`, FRP=`3`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`N/A_FINANCIAL`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `48.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `N/A_FINANCIAL`
- **Rating Bridge:** `A` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`A+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `FINANCIALS_EXCESS_RETURN_PB_AND_FWD_PE` | WACC `9.84%` (DGS10=`5.04%`, Beta=`1.17`) | Near Growth `11.2%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `$305.98` | Peer Comps (`16.08x`) `$641.34` | Fwd P/E `$1,188.06` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$711.79` → Qual Overlay `+0.0%` → News `+0.0%` = **`$711.79`**
- **Consensus Attribution:** More conservative than Street (-48.1% vs. $1372.78) due to live DGS10=5.04% WACC (9.84%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `A+`, Target `$711.79` (`-36.8%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `A+`, Target `$619.26` (`-45.0%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `A`, Target `$512.49` (`-54.5%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `A+`, Target `$555.20` (`-50.7%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `Nonex`, Rating `A+`, Target `$661.96` (`-41.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2023-12-31` (filed `2024-02-23`, accession `0000950170-24-019271`)
- Revenue `$28,542.0M` | EBITDA `$12,002.0M` (`42.05%`) | FCF `$3,821.0M` | Debt `$14,985.0M` | Cash `$10,228.0M` | Net Leverage `0.4x`

## 6. Provenance
- Model SHA-256: `de08c80da9ef541136ea2fcb0e84eec5283764ce2db531e70c8b4d2181eb9936` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001364742.json
