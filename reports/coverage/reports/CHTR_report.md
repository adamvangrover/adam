# Charter Communications, Inc. (CHTR) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Communication Services | **SIC:** `4841` (Cable & Other Pay Television Services) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `OUTPERFORM` | **Live Price `[OBSERVED]`:** `$181.58` | **ADAM Target `[CALCULATED]`:** `$410.41` (`+126.0%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$170.88` (`17` analysts)
- **Target Range (Bear / Base / Bull):** `$320.12` / `$410.41` / `$508.91`
- **4-Model Credit Arbitration:** ADAM `BB-` vs. S&P `BB+` / Moody's `Ba2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ASYMMETRIC_HY_DELEVERAGING_OPTION` — High-yield/leveraged equity offers torque if deleveraging succeeds, but credit tail risk remains elevated.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB-` (BRP=`2`, FRP=`5`, CICRA=`3`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `1.44σ`, 1Y EDF `480.0 bps`, Implied `B+`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `262.8 bps` vs. Benchmark `204.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB-` → Merton `-2` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `-1` → Qualitative `-1` → 8-K/News `+0` = **`BB-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.38%` (DGS10=`5.04%`, Beta=`1.15`) | Near Growth `4.78%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `$0.00` | Peer Comps (`9.07x`) `$839.69` | Fwd P/E `$478.19` | Reverse-DCF Implied FCF CAGR `12.3%`
- **Target Bridge:** Quant Intrinsic `$429.75` → Qual Overlay `-5.0%` → News `+0.5%` = **`$410.41`**
- **Consensus Attribution:** More constructive than Street (+140.2% vs. $170.88) driven by 10Y FCF compounding and peer-multiple rerating potential.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `5.06x`, Rating `BB-`, Target `$410.41` (`+126.0%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `5.27x`, Rating `B`, Target `$357.06` (`+96.6%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `6.32x`, Rating `B`, Target `$295.50` (`+62.7%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `5.75x`, Rating `B`, Target `$320.12` (`+76.3%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `5.62x`, Rating `B`, Target `$352.95` (`+94.4%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-01-30`, accession `0001091667-26-000017`)
- Revenue `$54,774.0M` | EBITDA `$21,619.0M` (`39.47%`) | FCF `$4,418.0M` | Debt `$109,928.0M` | Cash `$573.0M` | Net Leverage `5.06x`

## 6. Provenance
- Model SHA-256: `7abd3e103626cc9c79a5fd187ecec912c332728a45a4e3c16d7b6c1bf6343ac0` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001091667.json
