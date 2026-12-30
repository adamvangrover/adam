# GENERAL MOTORS COMPANY (GM) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Discretionary | **SIC:** `3711` (Motor Vehicles & Passenger Car Bodies) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED_CAPTIVE_FINANCE`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `OUTPERFORM` | **Live Price `[OBSERVED]`:** `$90.20` | **ADAM Target `[CALCULATED]`:** `$154.86` (`+71.7%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$103.33` (`24` analysts)
- **Target Range (Bear / Base / Bull):** `$120.79` / `$154.86` / `$192.03`
- **4-Model Credit Arbitration:** ADAM `B+` vs. S&P `BBB` / Moody's `Baa2` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `ASYMMETRIC_HY_DELEVERAGING_OPTION` — High-yield/leveraged equity offers torque if deleveraging succeeds, but credit tail risk remains elevated.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB` (BRP=`4`, FRP=`4`, CICRA=`4`)
- **Model B (Altman Z''):** `1.25` (`GREY`, Implied `B+`)
- **Model C (Merton / KMV):** Distance-to-Default `4.96σ`, 1Y EDF `26.0 bps`, Implied `A-`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `443.6 bps` vs. Benchmark `391.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB` → Merton `+1` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+0` → Qualitative `-1` → 8-K/News `-2` = **`B+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.57%` (DGS10=`5.04%`, Beta=`1.15`) | Near Growth `4.08%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `$331.60` | Peer Comps (`7.59x`) `$131.62` | Fwd P/E `$130.00` | Reverse-DCF Implied FCF CAGR `-20.5%`
- **Target Bridge:** Quant Intrinsic `$150.35` → Qual Overlay `+3.0%` → News `+0.0%` = **`$154.86`**
- **Consensus Attribution:** More constructive than Street (+49.9% vs. $103.33) driven by 10Y FCF compounding and peer-multiple rerating potential.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.44x`, Rating `B+`, Target `$154.86` (`+71.7%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.46x`, Rating `B+`, Target `$134.73` (`+49.4%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.55x`, Rating `B`, Target `$111.50` (`+23.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.5x`, Rating `B+`, Target `$120.79` (`+33.9%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `0.54x`, Rating `B`, Target `$117.69` (`+30.5%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-01-27`, accession `0001467858-26-000013`)
- Revenue `$167,971.0M` | EBITDA `$14,889.0M` (`8.86%`) | FCF `$17,564.0M` | Debt `$36,840.7M` | Cash `$30,245.0M` | Net Leverage `0.44x`

## 6. Provenance
- Model SHA-256: `08e61eddfbf8f48739227da2276064384d1814534325ac47c9efb0a999fb76e9` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001467858.json
