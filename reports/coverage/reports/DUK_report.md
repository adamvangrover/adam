# Duke Energy CORP (DUK) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Utilities | **SIC:** `4931` (Electric & Other Services Combined) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `OUTPERFORM` | **Live Price `[OBSERVED]`:** `$128.20` | **ADAM Target `[CALCULATED]`:** `$173.69` (`+35.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$135.50` (`19` analysts)
- **Target Range (Bear / Base / Bull):** `$135.48` / `$173.69` / `$215.38`
- **4-Model Credit Arbitration:** ADAM `BBB` vs. S&P `BBB+` / Moody's `Baa2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB+` (BRP=`2`, FRP=`6`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `61.8 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB+` → Merton `+1` → Altman `+0` → Cyclical `+1` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`BBB`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `6.56%` (DGS10=`5.04%`, Beta=`0.6`) | Near Growth `11.06%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$255.14` | Peer Comps (`11.91x`) `$162.39` | Fwd P/E `$98.38` | Reverse-DCF Implied FCF CAGR `2.9%`
- **Target Bridge:** Quant Intrinsic `$171.97` → Qual Overlay `+0.0%` → News `+1.0%` = **`$173.69`**
- **Consensus Attribution:** More constructive than Street (+28.2% vs. $135.50) driven by 10Y FCF compounding and peer-multiple rerating potential.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `5.47x`, Rating `BBB`, Target `$173.69` (`+35.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `5.7x`, Rating `BB+`, Target `$151.11` (`+17.9%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `6.84x`, Rating `BB+`, Target `$125.06` (`-2.4%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `6.22x`, Rating `BB+`, Target `$135.48` (`+5.7%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `5.7x`, Rating `BB+`, Target `$132.00` (`+3.0%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-26`, accession `0001326160-26-000014`)
- Revenue `$31,741.0M` | EBITDA `$16,330.0M` (`51.45%`) | FCF `$-1,694.0M` | Debt `$89,836.0M` | Cash `$451.0M` | Net Leverage `5.47x`

## 6. Provenance
- Model SHA-256: `da8b968531cd9325e40290de8559c451efbb9dfeaad2668cb232b576ac89a090` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001326160.json
