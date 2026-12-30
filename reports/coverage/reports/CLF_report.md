# CLEVELAND-CLIFFS INC. (CLF) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Energy & Industrials | **SIC:** `1000` (Metal Mining) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$13.81` | **ADAM Target `[CALCULATED]`:** `$0.85` (`-93.8%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$14.80` (`10` analysts)
- **Target Range (Bear / Base / Bull):** `$0.66` / `$0.85` / `$1.05`
- **4-Model Credit Arbitration:** ADAM `CCC+` vs. S&P `BB-` / Moody's `Ba3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B-` (BRP=`5`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `1.0` (`DISTRESS`, Implied `B`)
- **Model C (Merton / KMV):** Distance-to-Default `2.21σ`, 1Y EDF `210.0 bps`, Implied `BB`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `1119.0 bps` vs. Benchmark `1339.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B-` → Merton `+0` → Altman `+0` → Qualitative `-1` → 8-K/News `+0` = **`CCC+`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `10.38%` (DGS10=`5.04%`, Beta=`1.71`) | Near Growth `5.85%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `n/a` | Peer Comps (`7.13x`) `$0.89` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$0.89` → Qual Overlay `-5.0%` → News `+1.0%` = **`$0.85`**
- **Consensus Attribution:** More conservative than Street (-94.3% vs. $14.80) due to live DGS10=5.04% WACC (10.38%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `5.21x`, Rating `CCC+`, Target `$0.85` (`-93.8%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `5.42x`, Rating `CCC-`, Target `$0.74` (`-94.6%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `6.51x`, Rating `CCC-`, Target `$0.61` (`-95.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `5.92x`, Rating `CCC-`, Target `$0.66` (`-95.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-09`, accession `0000764065-26-000025`)
- Revenue `$18,610.0M` | EBITDA `$1,018.0M` (`5.47%`) | FCF `$-1,023.0M` | Debt `$5,376.0M` | Cash `$77.0M` | Net Leverage `5.21x`

## 6. Provenance
- Model SHA-256: `52e6d521c3f64e3fc826927f0a88b897df8a3f973c302c5759431eb6002f8177` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000764065.json
