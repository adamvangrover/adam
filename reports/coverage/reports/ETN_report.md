# EATON CORPORATION plc (ETN) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Industrials | **SIC:** `3590` (Misc Industrial & Commercial Machinery & Equipment) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$329.10` | **ADAM Target `[CALCULATED]`:** `$274.39` (`-16.6%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$436.46` (`26` analysts)
- **Target Range (Bear / Base / Bull):** `$214.02` / `$274.39` / `$340.24`
- **4-Model Credit Arbitration:** ADAM `A` vs. S&P `A-` / Moody's `A3` (`IN_LINE_WITH_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB+` (BRP=`2`, FRP=`4`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `6.02σ`, 1Y EDF `12.0 bps`, Implied `A+`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `50.2 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB+` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`A`** (Confidence: `MEDIUM`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `10.6%` (DGS10=`5.04%`, Beta=`1.43`) | Near Growth `18.89%` | Terminal g `3.2%`
- **Method Outputs:** 10Y DCF `$214.85` | Peer Comps (`17.74x`) `$270.60` | Fwd P/E `$333.60` | Reverse-DCF Implied FCF CAGR `26.8%`
- **Target Bridge:** Quant Intrinsic `$273.02` → Qual Overlay `+0.0%` → News `+0.5%` = **`$274.39`**
- **Consensus Attribution:** More conservative than Street (-37.1% vs. $436.46) due to live DGS10=5.04% WACC (10.6%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `3.39x`, Rating `A`, Target `$274.39` (`-16.6%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `3.53x`, Rating `A-`, Target `$238.72` (`-27.5%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `4.23x`, Rating `A-`, Target `$197.56` (`-40.0%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `3.85x`, Rating `A-`, Target `$214.02` (`-35.0%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `3.76x`, Rating `A-`, Target `$208.54` (`-36.6%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-26`, accession `0001551182-26-000007`)
- Revenue `$27,448.0M` | EBITDA `$5,938.0M` (`21.63%`) | FCF `$3,553.0M` | Debt `$20,922.0M` | Cash `$818.0M` | Net Leverage `3.39x`

## 6. Provenance
- Model SHA-256: `dc298ae50a59feeb5e9103626b6eec679e918c72a7e0ec25588ee6865604c0e6` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001551182.json
