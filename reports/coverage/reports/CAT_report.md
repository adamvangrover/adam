# CATERPILLAR INC (CAT) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Industrials | **SIC:** `3531` (Construction Machinery & Equip) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED_CAPTIVE_FINANCE`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$575.76` | **ADAM Target `[CALCULATED]`:** `$445.15` (`-22.7%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$774.76` (`26` analysts)
- **Target Range (Bear / Base / Bull):** `$347.22` / `$445.15` / `$551.99`
- **4-Model Credit Arbitration:** ADAM `AAA` vs. S&P `A` / Moody's `A2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`2`, FRP=`1`, CICRA=`3`)
- **Model B (Altman Z''):** `7.24` (`SAFE`, Implied `AA`)
- **Model C (Merton / KMV):** Distance-to-Default `6.36σ`, 1Y EDF `8.0 bps`, Implied `AA-`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `45.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AAA`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `11.26%` (DGS10=`5.04%`, Beta=`1.44`) | Near Growth `10.84%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$332.29` | Peer Comps (`14.49x`) `$466.77` | Fwd P/E `$536.39` | Reverse-DCF Implied FCF CAGR `22.9%`
- **Target Bridge:** Quant Intrinsic `$445.15` → Qual Overlay `+0.0%` → News `+0.0%` = **`$445.15`**
- **Consensus Attribution:** More conservative than Street (-42.5% vs. $774.76) due to live DGS10=5.04% WACC (11.26%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.14x`, Rating `AAA`, Target `$445.15` (`-22.7%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.14x`, Rating `AAA`, Target `$387.28` (`-32.7%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.17x`, Rating `AA+`, Target `$320.51` (`-44.3%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.16x`, Rating `AAA`, Target `$347.22` (`-39.7%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `0.17x`, Rating `AA+`, Target `$338.31` (`-41.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-13`, accession `0000018230-26-000008`)
- Revenue `$67,589.0M` | EBITDA `$13,413.0M` (`19.84%`) | FCF `$8,918.0M` | Debt `$10,138.8M` | Cash `$8,307.0M` | Net Leverage `0.14x`

## 6. Provenance
- Model SHA-256: `015089529a8eb7c25bb4b536651d3d0b5251c6a8348a1517391fb2791cba7503` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000018230.json
