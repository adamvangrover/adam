# Vornado Realty Trust (VNO) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Real Estate | **SIC:** `6798` (Real Estate Investment Trusts) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$36.83` | **ADAM Target `[CALCULATED]`:** `$7.57` (`-79.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$39.00` (`13` analysts)
- **Target Range (Bear / Base / Bull):** `$5.90` / `$7.57` / `$9.39`
- **4-Model Credit Arbitration:** ADAM `CCC` vs. S&P `BB+` / Moody's `Ba1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B-` (BRP=`5`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `0.46` (`DISTRESS`, Implied `B-`)
- **Model C (Merton / KMV):** Distance-to-Default `4.82σ`, 1Y EDF `26.0 bps`, Implied `A-`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `1584.0 bps` vs. Benchmark `1335.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B-` → Merton `+0` → Altman `+0` → Cyclical `-1` → Secular `-1` → Policy/LMT `+0` → Qualitative `-2` → 8-K/News `+0` = **`CCC`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `9.01%` (DGS10=`5.04%`, Beta=`1.1`) | Near Growth `3.56%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `$56.83` | Peer Comps (`15.81x`) `$5.45` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$8.18` → Qual Overlay `-8.0%` → News `+0.5%` = **`$7.57`**
- **Consensus Attribution:** More conservative than Street (-80.6% vs. $39.00) due to live DGS10=5.04% WACC (9.01%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `9.57x`, Rating `CCC`, Target `$7.57` (`-79.4%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `9.96x`, Rating `CCC-`, Target `$6.59` (`-82.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `11.96x`, Rating `CCC-`, Target `$5.45` (`-85.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `10.87x`, Rating `CCC-`, Target `$5.90` (`-84.0%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `9.96x`, Rating `CCC-`, Target `$7.04` (`-80.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-09`, accession `0000899689-26-000009`)
- Revenue `$1,810.4M` | EBITDA `$786.0M` (`43.42%`) | FCF `$1,214.5M` | Debt `$8,193.9M` | Cash `$675.4M` | Net Leverage `9.57x`

## 6. Provenance
- Model SHA-256: `4b0cb325cfcac68c987271e8263085dcf8296368e65d28d1520dd98e710611f1` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000899689.json
