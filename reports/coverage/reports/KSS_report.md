# KOHL’S CORP (KSS) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Discretionary | **SIC:** `5311` (Retail-Department Stores) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$22.50` | **ADAM Target `[CALCULATED]`:** `$7.91` (`-64.8%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$23.88` (`12` analysts)
- **Target Range (Bear / Base / Bull):** `$6.17` / `$7.91` / `$9.81`
- **4-Model Credit Arbitration:** ADAM `CCC+` vs. S&P `B+` / Moody's `B1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`5`, FRP=`5`, CICRA=`5`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `1.75σ`, 1Y EDF `480.0 bps`, Implied `B+`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `1119.0 bps` vs. Benchmark `1335.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `+0` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `-1` → Qualitative `-2` → 8-K/News `+0` = **`CCC+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `8.57%` (DGS10=`5.04%`, Beta=`1.36`) | Near Growth `-1.59%` | Terminal g `0.0%`
- **Method Outputs:** 10Y DCF `$47.56` | Peer Comps (`6.94x`) `$5.86` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$8.79` → Qual Overlay `-10.0%` → News `+0.0%` = **`$7.91`**
- **Consensus Attribution:** More conservative than Street (-66.9% vs. $23.88) due to live DGS10=5.04% WACC (8.57%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `4.24x`, Rating `CCC+`, Target `$7.91` (`-64.8%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `4.42x`, Rating `CCC`, Target `$6.88` (`-69.4%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `5.3x`, Rating `CCC-`, Target `$5.70` (`-74.7%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `4.82x`, Rating `CCC`, Target `$6.17` (`-72.6%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `5.17x`, Rating `CCC-`, Target `$6.01` (`-73.3%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-01-31` (filed `2026-03-19`, accession `0001193125-26-115982`)
- Revenue `$15,527.0M` | EBITDA `$1,324.0M` (`8.53%`) | FCF `$1,008.0M` | Debt `$6,336.0M` | Cash `$723.0M` | Net Leverage `4.24x`

## 6. Provenance
- Model SHA-256: `e18e1c87db8e8376fb7974cf46dc997dab8d8562fe6589e0ae5048fc7be325d7` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000885639.json
