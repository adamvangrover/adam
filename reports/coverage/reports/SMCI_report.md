# SUPER MICRO COMPUTER, INC. (SMCI) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Information Technology | **SIC:** `3571` (Electronic Computers) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `OUTPERFORM` | **Live Price `[OBSERVED]`:** `$26.05` | **ADAM Target `[CALCULATED]`:** `$69.62` (`+167.3%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$43.07` (`15` analysts)
- **Target Range (Bear / Base / Bull):** `$54.30` / `$69.62` / `$86.33`
- **4-Model Credit Arbitration:** ADAM `BB` vs. S&P `BB` / Moody's `Ba2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ASYMMETRIC_HY_DELEVERAGING_OPTION` — High-yield/leveraged equity offers torque if deleveraging succeeds, but credit tail risk remains elevated.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB-` (BRP=`4`, FRP=`2`, CICRA=`4`)
- **Model B (Altman Z''):** `6.2` (`SAFE`, Implied `BBB+`)
- **Model C (Merton / KMV):** Distance-to-Default `1.62σ`, 1Y EDF `480.0 bps`, Implied `B+`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `217.8 bps` vs. Benchmark `204.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB-` → Merton `-1` → Altman `+0` → Cyclical `-1` → Secular `+1` → Policy/LMT `-1` → Qualitative `-1` → 8-K/News `+0` = **`BB`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `10.88%` (DGS10=`5.04%`, Beta=`1.85`) | Near Growth `14.0%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `$64.69` | Peer Comps (`14.63x`) `$111.71` | Fwd P/E `$117.58` | Reverse-DCF Implied FCF CAGR `-3.6%`
- **Target Bridge:** Quant Intrinsic `$75.67` → Qual Overlay `-8.0%` → News `+0.0%` = **`$69.62`**
- **Consensus Attribution:** More constructive than Street (+61.7% vs. $43.07) driven by 10Y FCF compounding and peer-multiple rerating potential.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.5x`, Rating `BB`, Target `$69.62` (`+167.3%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.52x`, Rating `BB`, Target `$60.57` (`+132.5%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.62x`, Rating `BB-`, Target `$50.13` (`+92.4%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.57x`, Rating `BB`, Target `$54.30` (`+108.4%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `0.61x`, Rating `BB-`, Target `$52.91` (`+103.1%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-06-30` (filed `2026-08-31`, accession `0001375365-26-000022`)
- Revenue `$39,063.1M` | EBITDA `$4,551.5M` (`11.65%`) | FCF `$-6,971.9M` | Debt `$9,178.5M` | Cash `$6,912.6M` | Net Leverage `0.5x`

## 6. Provenance
- Model SHA-256: `9e22b79b547f7a49ca16b3fa7f798f4959d19ed59eb5c0e5a6b05aacc0e178c3` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001375365.json
