# CLEVELAND-CLIFFS INC. (CLF) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Materials | **SIC:** `1000` (Metal Mining) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$13.77` | **ADAM Target `[CALCULATED]`:** `$0.86` (`-93.8%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$14.80` (`10` analysts)
- **Target Range (Bear / Base / Bull):** `$0.67` / `$0.86` / `$1.07`
- **4-Model Credit Arbitration:** ADAM `CCC+` vs. S&P `BB-` / Moody's `Ba3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B-` (BRP=`5`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `1.0` (`DISTRESS`, Implied `B`)
- **Model C (Merton / KMV):** Distance-to-Default `2.21σ`, 1Y EDF `210.0 bps`, Implied `BB`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `1119.0 bps` vs. Benchmark `1335.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B-` → Merton `+0` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+0` → Qualitative `-1` → 8-K/News `+0` = **`CCC+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `10.38%` (DGS10=`5.04%`, Beta=`1.71`) | Near Growth `5.85%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `n/a` | Peer Comps (`7.44x`) `$0.89` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$0.89` → Qual Overlay `-5.0%` → News `+1.5%` = **`$0.86`**
- **Consensus Attribution:** More conservative than Street (-94.2% vs. $14.80) due to live DGS10=5.04% WACC (10.38%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `5.21x`, Rating `CCC+`, Target `$0.86` (`-93.8%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `5.42x`, Rating `CCC-`, Target `$0.75` (`-94.6%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `6.51x`, Rating `CCC-`, Target `$0.62` (`-95.5%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `5.92x`, Rating `CCC-`, Target `$0.67` (`-95.1%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `6.35x`, Rating `CCC-`, Target `$0.65` (`-95.3%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-09`, accession `0000764065-26-000025`)
- Revenue `$18,610.0M` | EBITDA `$1,018.0M` (`5.47%`) | FCF `$-1,023.0M` | Debt `$5,376.0M` | Cash `$77.0M` | Net Leverage `5.21x`

## 6. Provenance
- Model SHA-256: `8faee37876651c00bebbcdd65780021444a2ef3e3ea11369fe964e401f409ef4` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000764065.json
