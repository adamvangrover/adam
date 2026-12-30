# Intel Corporation (INTC) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Information Technology | **SIC:** `3674` (Semiconductors & Related Devices) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$56.78` | **ADAM Target `[CALCULATED]`:** `$32.97` (`-41.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$86.81` (`42` analysts)
- **Target Range (Bear / Base / Bull):** `$25.72` / `$32.97` / `$40.88`
- **4-Model Credit Arbitration:** ADAM `BB` vs. S&P `BBB` / Moody's `Baa2` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB-` (BRP=`4`, FRP=`2`, CICRA=`4`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `2.74σ`, 1Y EDF `135.0 bps`, Implied `BB+`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `217.8 bps` vs. Benchmark `204.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB-` → Merton `+0` → Altman `+0` → Cyclical `-1` → Secular `-1` → Policy/LMT `+0` → Qualitative `-2` → 8-K/News `+0` = **`BB`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `10.45%` (DGS10=`5.04%`, Beta=`1.35`) | Near Growth `7.59%` | Terminal g `2.0%`
- **Method Outputs:** 10Y DCF `$26.20` | Peer Comps (`13.98x`) `$54.88` | Fwd P/E `$28.81` | Reverse-DCF Implied FCF CAGR `24.9%`
- **Target Bridge:** Quant Intrinsic `$36.63` → Qual Overlay `-10.0%` → News `+0.0%` = **`$32.97`**
- **Consensus Attribution:** More conservative than Street (-62.0% vs. $86.81) due to live DGS10=5.04% WACC (10.45%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `-0.2x`, Rating `BB`, Target `$32.97` (`-41.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `-0.21x`, Rating `BB`, Target `$28.68` (`-49.5%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `-0.25x`, Rating `BB-`, Target `$23.74` (`-58.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `-0.23x`, Rating `BB`, Target `$25.72` (`-54.7%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `-0.25x`, Rating `BB-`, Target `$25.06` (`-55.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-27` (filed `2026-01-23`, accession `0000050863-26-000011`)
- Revenue `$52,853.0M` | EBITDA `$19,135.0M` (`36.2%`) | FCF `$-4,949.0M` | Debt `$50,134.0M` | Cash `$54,005.0M` | Net Leverage `-0.2x`

## 6. Provenance
- Model SHA-256: `cf474b4fff7b21818cb9a7b75c1bcdd50c9e8a082d0062d056b39e7643c69b1e` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000050863.json
