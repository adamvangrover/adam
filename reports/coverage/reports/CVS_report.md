# CVS HEALTH Corp (CVS) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Health Care | **SIC:** `5912` (Retail-Drug Stores and Proprietary Stores) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$80.14` | **ADAM Target `[CALCULATED]`:** `$89.23` (`+11.3%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$109.19` (`26` analysts)
- **Target Range (Bear / Base / Bull):** `$69.60` / `$89.23` / `$110.65`
- **4-Model Credit Arbitration:** ADAM `BB` vs. S&P `BBB` / Moody's `Baa3` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB` (BRP=`4`, FRP=`4`, CICRA=`3`)
- **Model B (Altman Z''):** `1.22` (`GREY`, Implied `B+`)
- **Model C (Merton / KMV):** Distance-to-Default `5.38σ`, 1Y EDF `18.0 bps`, Implied `A`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `217.8 bps` vs. Benchmark `204.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB` → Merton `+1` → Altman `+0` → Cyclical `+1` → Secular `+0` → Policy/LMT `-1` → Qualitative `-1` → 8-K/News `+0` = **`BB`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.2%` (DGS10=`5.04%`, Beta=`0.8`) | Near Growth `4.96%` | Terminal g `2.0%`
- **Method Outputs:** 10Y DCF `$100.39` | Peer Comps (`8.97x`) `$88.43` | Fwd P/E `$90.03` | Reverse-DCF Implied FCF CAGR `1.9%`
- **Target Bridge:** Quant Intrinsic `$92.95` → Qual Overlay `-5.0%` → News `+1.0%` = **`$89.23`**
- **Consensus Attribution:** More conservative than Street (-18.3% vs. $109.19) due to live DGS10=5.04% WACC (7.2%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `2.87x`, Rating `BB`, Target `$89.23` (`+11.3%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `2.99x`, Rating `BB`, Target `$77.63` (`-3.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `3.59x`, Rating `BB-`, Target `$64.25` (`-19.8%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `3.26x`, Rating `BB`, Target `$69.60` (`-13.2%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `3.19x`, Rating `BB`, Target `$76.74` (`-4.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-10`, accession `0000064803-26-000010`)
- Revenue `$402,067.0M` | EBITDA `$17,294.0M` (`4.3%`) | FCF `$7,807.0M` | Debt `$64,570.0M` | Cash `$14,887.0M` | Net Leverage `2.87x`

## 6. Provenance
- Model SHA-256: `731526e4719e5370055e61c8e4bacfb3ee81a6037a7d8bd0c9323ca41dc9f629` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000064803.json
