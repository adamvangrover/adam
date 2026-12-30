# SNAP INC (SNAP) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Communication Services | **SIC:** `7370` (Services-Computer Programming, Data Processing, Etc.) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$5.75` | **ADAM Target `[CALCULATED]`:** `$0.74` (`-87.1%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$6.88` (`36` analysts)
- **Target Range (Bear / Base / Bull):** `$0.58` / `$0.74` / `$0.92`
- **4-Model Credit Arbitration:** ADAM `B-` vs. S&P `B+` / Moody's `B1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`5`, FRP=`5`, CICRA=`4`)
- **Model B (Altman Z''):** `-2.53` (`DISTRESS`, Implied `CCC+`)
- **Model C (Merton / KMV):** Distance-to-Default `3.14σ`, 1Y EDF `85.0 bps`, Implied `BBB-`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `698.4 bps` vs. Benchmark `391.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `+0` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `-1` → Qualitative `-1` → 8-K/News `+0` = **`B-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `12.04%` (DGS10=`5.04%`, Beta=`1.94`) | Near Growth `11.56%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$4.35` | Peer Comps (`12.0x`) `$0.52` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$0.78` → Qual Overlay `-5.0%` → News `+0.0%` = **`$0.74`**
- **Consensus Attribution:** More conservative than Street (-89.2% vs. $6.88) due to live DGS10=5.04% WACC (12.04%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `3.78x`, Rating `B-`, Target `$0.74` (`-87.1%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `3.94x`, Rating `CCC+`, Target `$0.64` (`-88.9%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `4.72x`, Rating `CCC+`, Target `$0.53` (`-90.8%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `4.29x`, Rating `CCC+`, Target `$0.58` (`-89.9%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `3.94x`, Rating `CCC+`, Target `$0.69` (`-88.0%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-05`, accession `0001564408-26-000013`)
- Revenue `$5,931.4M` | EBITDA `$189.4M` (`3.19%`) | FCF `$437.2M` | Debt `$3,486.4M` | Cash `$2,770.7M` | Net Leverage `3.78x`

## 6. Provenance
- Model SHA-256: `29e63d77ddc360c97dbf5522f5da9b0d3e50b3b0907be5812aa618314897b75a` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001564408.json
