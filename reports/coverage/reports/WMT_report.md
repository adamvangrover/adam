# Walmart Inc. (WMT) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Staples | **SIC:** `5331` (Retail-Variety Stores) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$123.89` | **ADAM Target `[CALCULATED]`:** `$62.31` (`-49.7%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$136.52` (`42` analysts)
- **Target Range (Bear / Base / Bull):** `$48.60` / `$62.31` / `$77.26`
- **4-Model Credit Arbitration:** ADAM `A+` vs. S&P `AA` / Moody's `Aa2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A-` (BRP=`3`, FRP=`2`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `48.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `A-` → Merton `+1` → Altman `+0` → Cyclical `+1` → Secular `+0` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`A+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.69%` (DGS10=`5.04%`, Beta=`0.65`) | Near Growth `5.22%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$34.03` | Peer Comps (`15.76x`) `$83.48` | Fwd P/E `$58.51` | Reverse-DCF Implied FCF CAGR `28.9%`
- **Target Bridge:** Quant Intrinsic `$58.67` → Qual Overlay `+5.0%` → News `+1.2%` = **`$62.31`**
- **Consensus Attribution:** More conservative than Street (-54.4% vs. $136.52) due to live DGS10=5.04% WACC (7.69%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `1.57x`, Rating `A+`, Target `$62.31` (`-49.7%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `1.63x`, Rating `A+`, Target `$54.21` (`-56.2%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `1.96x`, Rating `A`, Target `$44.86` (`-63.8%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `1.78x`, Rating `A+`, Target `$48.60` (`-60.8%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `1.74x`, Rating `A+`, Target `$53.59` (`-56.7%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-01-31` (filed `2026-03-13`, accession `0000104169-26-000055`)
- Revenue `$706,413.0M` | EBITDA `$44,028.0M` (`6.23%`) | FCF `$14,923.0M` | Debt `$82,534.0M` | Cash `$13,432.0M` | Net Leverage `1.57x`

## 6. Provenance
- Model SHA-256: `e9253c409774f7eb8042ce949eee4d8e3c3be0ad2fecdbf4eb97c47742ebb586` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000104169.json
