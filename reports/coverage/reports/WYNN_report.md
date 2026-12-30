# WYNN RESORTS, LIMITED (WYNN) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Discretionary | **SIC:** `7011` (Hotels & Motels) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$80.00` | **ADAM Target `[CALCULATED]`:** `$26.06` (`-67.4%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$112.85` (`20` analysts)
- **Target Range (Bear / Base / Bull):** `$20.33` / `$26.06` / `$32.31`
- **4-Model Credit Arbitration:** ADAM `B-` vs. S&P `BB-` / Moody's `B1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`5`, FRP=`5`, CICRA=`4`)
- **Model B (Altman Z''):** `0.75` (`DISTRESS`, Implied `B`)
- **Model C (Merton / KMV):** Distance-to-Default `4.47σ`, 1Y EDF `38.0 bps`, Implied `BBB+`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `698.4 bps` vs. Benchmark `391.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `+0` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+0` → Qualitative `-1` → 8-K/News `+0` = **`B-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `8.5%` (DGS10=`5.04%`, Beta=`1.12`) | Near Growth `4.59%` | Terminal g `2.0%`
- **Method Outputs:** 10Y DCF `$31.81` | Peer Comps (`9.54x`) `$20.06` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$25.93` → Qual Overlay `+0.0%` → News `+0.5%` = **`$26.06`**
- **Consensus Attribution:** More conservative than Street (-76.9% vs. $112.85) due to live DGS10=5.04% WACC (8.5%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `5.23x`, Rating `B-`, Target `$26.06` (`-67.4%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `5.45x`, Rating `CCC`, Target `$22.67` (`-71.7%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `6.54x`, Rating `CCC`, Target `$18.76` (`-76.5%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `5.94x`, Rating `CCC`, Target `$20.33` (`-74.6%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `5.81x`, Rating `CCC`, Target `$22.41` (`-72.0%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-03-02`, accession `0001174922-26-000013`)
- Revenue `$7,137.9M` | EBITDA `$1,739.0M` (`24.36%`) | FCF `$692.2M` | Debt `$10,734.2M` | Cash `$1,642.2M` | Net Leverage `5.23x`

## 6. Provenance
- Model SHA-256: `cbe9eb0e21b6e8883f5ad26f50eba451f1d60b76abce3bb343c14e56e32912cc` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001174922.json
