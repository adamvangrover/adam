# The Goldman Sachs Group, Inc. (GS) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Financials | **SIC:** `6211` (Security Brokers, Dealers & Flotation Companies) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$802.89` | **ADAM Target `[CALCULATED]`:** `$830.00` (`+3.4%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$1,010.52` (`21` analysts)
- **Target Range (Bear / Base / Bull):** `$647.40` / `$830.00` / `$1029.20`
- **4-Model Credit Arbitration:** ADAM `A+` vs. S&P `BBB+` / Moody's `A2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA-` (BRP=`2`, FRP=`2`, CICRA=`3`)
- **Model B (Altman Z''):** `None` (`N/A_FINANCIAL`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `3.54σ`, 1Y EDF `55.0 bps`, Implied `BBB`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `48.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `N/A_FINANCIAL`
- **Rating Bridge:** `AA-` → Merton `-1` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`A+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `FINANCIALS_EXCESS_RETURN_PB_AND_FWD_PE` | WACC `6.5%` (DGS10=`5.04%`, Beta=`1.42`) | Near Growth `14.0%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$737.83` | Peer Comps (`12.18x`) `$714.60` | Fwd P/E `$1,037.57` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$830.00` → Qual Overlay `+0.0%` → News `+0.0%` = **`$830.00`**
- **Consensus Attribution:** More conservative than Street (-17.9% vs. $1010.52) due to live DGS10=5.04% WACC (6.5%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `A+`, Target `$830.00` (`+3.4%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `A+`, Target `$722.10` (`-10.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `A`, Target `$597.60` (`-25.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `A+`, Target `$647.40` (`-19.4%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `Nonex`, Rating `A+`, Target `$771.90` (`-3.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-25`, accession `0000886982-26-000091`)
- Revenue `$58,283.0M` | EBITDA `$24,034.0M` (`41.24%`) | FCF `$-47,218.0M` | Debt `$949,425.0M` | Cash `$1,162,913.0M` | Net Leverage `-8.88x`

## 6. Provenance
- Model SHA-256: `54254e41e7f8a68946b215d617e6388a6f0cb05040a7b8b7bb9324bb002e2614` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000886982.json
