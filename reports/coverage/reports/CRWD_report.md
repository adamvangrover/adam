# CROWDSTRIKE HOLDINGS, INC. (CRWD) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Information Technology | **SIC:** `7372` (Services-Prepackaged Software) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$278.79` | **ADAM Target `[CALCULATED]`:** `$24.67` (`-91.2%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$257.89` (`50` analysts)
- **Target Range (Bear / Base / Bull):** `$19.24` / `$24.67` / `$30.59`
- **4-Model Credit Arbitration:** ADAM `A` vs. S&P `BBB-` / Moody's `Baa3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB+` (BRP=`3`, FRP=`3`, CICRA=`2`)
- **Model B (Altman Z''):** `43.01` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `50.2 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB+` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`A`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `10.79%` (DGS10=`5.04%`, Beta=`1.28`) | Near Growth `24.0%` | Terminal g `3.5%`
- **Method Outputs:** 10Y DCF `$51.36` | Peer Comps (`23.73x`) `$9.87` | Fwd P/E `$45.30` | Reverse-DCF Implied FCF CAGR `55.0%`
- **Target Bridge:** Quant Intrinsic `$24.97` → Qual Overlay `+0.0%` → News `-1.2%` = **`$24.67`**
- **Consensus Attribution:** More conservative than Street (-90.4% vs. $257.89) due to live DGS10=5.04% WACC (10.79%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `-24.08x`, Rating `A`, Target `$24.67` (`-91.2%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `-25.08x`, Rating `A`, Target `$21.46` (`-92.3%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `-30.1x`, Rating `A-`, Target `$17.76` (`-93.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `-27.36x`, Rating `A`, Target `$19.24` (`-93.1%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `-25.08x`, Rating `A`, Target `$22.94` (`-91.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-01-31` (filed `2026-03-05`, accession `0001535527-26-000010`)
- Revenue `$4,812.0M` | EBITDA `$191.9M` (`3.99%`) | FCF `$1,310.2M` | Debt `$746.6M` | Cash `$5,366.6M` | Net Leverage `-24.08x`

## 6. Provenance
- Model SHA-256: `645b9bc2104f8a008fc6613b7c5e4ec172d79ef5aae0143553b6f7cd27490c3c` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001535527.json
