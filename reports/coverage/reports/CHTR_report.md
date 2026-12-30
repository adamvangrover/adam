# Charter Communications, Inc. (CHTR) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Telecom & Media | **SIC:** `4841` (Cable & Other Pay Television Services) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `OUTPERFORM` | **Live Price `[OBSERVED]`:** `$182.95` | **ADAM Target `[CALCULATED]`:** `$377.35` (`+106.3%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$170.88` (`17` analysts)
- **Target Range (Bear / Base / Bull):** `$294.33` / `$377.35` / `$467.91`
- **4-Model Credit Arbitration:** ADAM `BB-` vs. S&P `BB+` / Moody's `Ba2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ASYMMETRIC_HY_DELEVERAGING_OPTION` — High-yield/leveraged equity offers torque if deleveraging succeeds, but credit tail risk remains elevated.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB-` (BRP=`2`, FRP=`5`, CICRA=`3`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `1.44σ`, 1Y EDF `480.0 bps`, Implied `B+`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `262.8 bps` vs. Benchmark `205.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB-` → Merton `-2` → Altman `+0` → Qualitative `-1` → 8-K/News `+0` = **`BB-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.38%` (DGS10=`5.04%`, Beta=`1.15`) | Near Growth `4.78%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `$0.00` | Peer Comps (`7.71x`) `$570.51` | Fwd P/E `$406.07` | Reverse-DCF Implied FCF CAGR `12.3%`
- **Target Bridge:** Quant Intrinsic `$395.13` → Qual Overlay `-5.0%` → News `+0.5%` = **`$377.35`**
- **Consensus Attribution:** More constructive than Street (+120.8% vs. $170.88) driven by 10Y FCF compounding and peer-multiple rerating potential.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `5.06x`, Rating `BB-`, Target `$377.35` (`+106.3%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `5.27x`, Rating `B`, Target `$328.29` (`+79.4%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `6.32x`, Rating `B`, Target `$271.69` (`+48.5%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `5.75x`, Rating `B`, Target `$294.33` (`+60.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-01-30`, accession `0001091667-26-000017`)
- Revenue `$54,774.0M` | EBITDA `$21,619.0M` (`39.47%`) | FCF `$4,418.0M` | Debt `$109,928.0M` | Cash `$573.0M` | Net Leverage `5.06x`

## 6. Provenance
- Model SHA-256: `56675c49d3cf89e9f48fb0b7a1738d4eae5c45a5c15e3d03011c8ca262d3c420` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001091667.json
