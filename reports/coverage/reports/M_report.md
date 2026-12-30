# Macy's, Inc. (M) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Discretionary | **SIC:** `5311` (Retail-Department Stores) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `OUTPERFORM` | **Live Price `[OBSERVED]`:** `$17.56` | **ADAM Target `[CALCULATED]`:** `$22.64` (`+28.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$23.20` (`10` analysts)
- **Target Range (Bear / Base / Bull):** `$17.66` / `$22.64` / `$28.07`
- **4-Model Credit Arbitration:** ADAM `BB-` vs. S&P `BB+` / Moody's `Ba2` (`CAUTIOUS_VS_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `ASYMMETRIC_HY_DELEVERAGING_OPTION` — High-yield/leveraged equity offers torque if deleveraging succeeds, but credit tail risk remains elevated.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB-` (BRP=`5`, FRP=`3`, CICRA=`4`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `3.4σ`, 1Y EDF `85.0 bps`, Implied `BBB-`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `262.8 bps` vs. Benchmark `204.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB-` → Merton `+1` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+0` → Qualitative `-1` → 8-K/News `+0` = **`BB-`** (Confidence: `MEDIUM`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.58%` (DGS10=`5.04%`, Beta=`1.23`) | Near Growth `-1.75%` | Terminal g `0.5%`
- **Method Outputs:** 10Y DCF `$30.90` | Peer Comps (`7.14x`) `$22.08` | Fwd P/E `$19.28` | Reverse-DCF Implied FCF CAGR `-8.8%`
- **Target Bridge:** Quant Intrinsic `$24.09` → Qual Overlay `-6.0%` → News `+0.0%` = **`$22.64`**
- **Consensus Attribution:** Aligned with Street consensus (-2.4% vs. mean $23.20).

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `2.79x`, Rating `BB-`, Target `$22.64` (`+28.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `2.91x`, Rating `BB-`, Target `$19.70` (`+12.2%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `3.49x`, Rating `B+`, Target `$16.30` (`-7.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `3.17x`, Rating `BB-`, Target `$17.66` (`+0.6%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `3.4x`, Rating `B+`, Target `$17.21` (`-2.0%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-01-31` (filed `2026-03-27`, accession `0001628280-26-021721`)
- Revenue `$21,764.0M` | EBITDA `$1,354.0M` (`6.22%`) | FCF `$1,057.0M` | Debt `$4,997.0M` | Cash `$1,220.0M` | Net Leverage `2.79x`

## 6. Provenance
- Model SHA-256: `42d5545ee306014225fe9d870c499c6ff04e08cb5c26a2d01f7136d7f4d6dfbf` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000794367.json
