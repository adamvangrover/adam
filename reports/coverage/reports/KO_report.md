# COCA COLA CO (KO) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Staples | **SIC:** `2080` (Beverages) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$94.54` | **ADAM Target `[CALCULATED]`:** `$52.09` (`-44.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$101.36` (`25` analysts)
- **Target Range (Bear / Base / Bull):** `$40.63` / `$52.09` / `$64.59`
- **4-Model Credit Arbitration:** ADAM `AAA` vs. S&P `A+` / Moody's `A1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`1`, FRP=`2`, CICRA=`1`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `45.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Cyclical `+1` → Secular `+0` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AAA`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.46%` (DGS10=`5.04%`, Beta=`0.6`) | Near Growth `5.54%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$23.74` | Peer Comps (`17.71x`) `$58.37` | Fwd P/E `$71.84` | Reverse-DCF Implied FCF CAGR `31.0%`
- **Target Bridge:** Quant Intrinsic `$51.32` → Qual Overlay `+0.0%` → News `+1.5%` = **`$52.09`**
- **Consensus Attribution:** More conservative than Street (-48.6% vs. $101.36) due to live DGS10=5.04% WACC (7.46%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `1.74x`, Rating `AAA`, Target `$52.09` (`-44.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `1.81x`, Rating `AAA`, Target `$45.32` (`-52.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `2.17x`, Rating `AA+`, Target `$37.50` (`-60.3%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `1.98x`, Rating `AAA`, Target `$40.63` (`-57.0%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `1.81x`, Rating `AAA`, Target `$48.44` (`-48.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-20`, accession `0001628280-26-010047`)
- Revenue `$47,941.0M` | EBITDA `$14,812.0M` (`30.9%`) | FCF `$5,296.0M` | Debt `$41,546.0M` | Cash `$15,802.0M` | Net Leverage `1.74x`

## 6. Provenance
- Model SHA-256: `03e6c12f68fa6d7da5a23b3d490d4578e2dea5e8a9a34ceae158bae7cd650efc` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000021344.json
