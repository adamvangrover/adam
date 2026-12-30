# Linde plc (LIN) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Materials | **SIC:** `2810` (Industrial Inorganic Chemicals) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$507.73` | **ADAM Target `[CALCULATED]`:** `$294.64` (`-42.0%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$558.72` (`27` analysts)
- **Target Range (Bear / Base / Bull):** `$229.82` / `$294.64` / `$365.35`
- **4-Model Credit Arbitration:** ADAM `A` vs. S&P `A` / Moody's `A2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A` (BRP=`2`, FRP=`3`, CICRA=`2`)
- **Model B (Altman Z''):** `6.44` (`SAFE`, Implied `A`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `50.2 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `A` → Merton `+1` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+0` → Qualitative `-1` → 8-K/News `+0` = **`A`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.42%` (DGS10=`5.04%`, Beta=`0.85`) | Near Growth `4.91%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `$182.42` | Peer Comps (`14.59x`) `$373.40` | Fwd P/E `$328.10` | Reverse-DCF Implied FCF CAGR `23.1%`
- **Target Bridge:** Quant Intrinsic `$294.64` → Qual Overlay `+0.0%` → News `+0.0%` = **`$294.64`**
- **Consensus Attribution:** More conservative than Street (-47.3% vs. $558.72) due to live DGS10=5.04% WACC (8.42%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `1.79x`, Rating `A`, Target `$294.64` (`-42.0%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `1.87x`, Rating `A`, Target `$256.34` (`-49.5%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `2.24x`, Rating `A-`, Target `$212.14` (`-58.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `2.04x`, Rating `A`, Target `$229.82` (`-54.7%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `1.87x`, Rating `A`, Target `$274.02` (`-46.0%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-25`, accession `0001628280-26-011430`)
- Revenue `$33,986.0M` | EBITDA `$12,686.0M` (`37.33%`) | FCF `$5,089.0M` | Debt `$26,702.0M` | Cash `$3,947.0M` | Net Leverage `1.79x`

## 6. Provenance
- Model SHA-256: `e70de3d7cf56dba756147a8925c68ac61a7cbe2fdf1ecc48b91aa6f944bced2b` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001707925.json
