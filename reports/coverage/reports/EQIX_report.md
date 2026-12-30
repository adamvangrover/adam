# EQUINIX INC (EQIX) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Real Estate | **SIC:** `6798` (Real Estate Investment Trusts) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$1063.82` | **ADAM Target `[CALCULATED]`:** `$526.64` (`-50.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$1,230.44` (`32` analysts)
- **Target Range (Bear / Base / Bull):** `$410.78` / `$526.64` / `$653.03`
- **4-Model Credit Arbitration:** ADAM `BB` vs. S&P `BBB` / Moody's `Baa2` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B+` (BRP=`3`, FRP=`6`, CICRA=`2`)
- **Model B (Altman Z''):** `4.72` (`SAFE`, Implied `BBB`)
- **Model C (Merton / KMV):** Distance-to-Default `9.02σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `217.8 bps` vs. Benchmark `204.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B+` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`BB`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.08%` (DGS10=`5.04%`, Beta=`0.8`) | Near Growth `9.33%` | Terminal g `3.2%`
- **Method Outputs:** 10Y DCF `$291.02` | Peer Comps (`21.01x`) `$684.57` | Fwd P/E `$494.10` | Reverse-DCF Implied FCF CAGR `28.7%`
- **Target Bridge:** Quant Intrinsic `$489.90` → Qual Overlay `+7.0%` → News `+0.5%` = **`$526.64`**
- **Consensus Attribution:** More conservative than Street (-57.2% vs. $1230.44) due to live DGS10=5.04% WACC (8.08%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `5.59x`, Rating `BB`, Target `$526.64` (`-50.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `5.82x`, Rating `B+`, Target `$458.18` (`-56.9%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `6.98x`, Rating `B+`, Target `$379.18` (`-64.4%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `6.35x`, Rating `B+`, Target `$410.78` (`-61.4%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `6.21x`, Rating `B+`, Target `$400.25` (`-62.4%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-11`, accession `0001101239-26-000032`)
- Revenue `$9,217.0M` | EBITDA `$3,898.0M` (`42.29%`) | FCF `$-400.0M` | Debt `$24,138.0M` | Cash `$2,362.0M` | Net Leverage `5.59x`

## 6. Provenance
- Model SHA-256: `be45ceedb3551ffeb8d8ed63f1573e6f77f0a1f4ae2bf7d2374b4087ba23e9e4` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001101239.json
