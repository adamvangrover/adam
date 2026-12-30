# Prologis, Inc. (PLD) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Real Estate | **SIC:** `6798` (Real Estate Investment Trusts) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$131.03` | **ADAM Target `[CALCULATED]`:** `$122.75` (`-6.3%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$151.36` (`14` analysts)
- **Target Range (Bear / Base / Bull):** `$95.75` / `$122.75` / `$152.21`
- **4-Model Credit Arbitration:** ADAM `BB+` vs. S&P `A` / Moody's `A2` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB` (BRP=`3`, FRP=`5`, CICRA=`2`)
- **Model B (Altman Z''):** `3.52` (`SAFE`, Implied `BB+`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `186.2 bps` vs. Benchmark `204.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`BB+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.49%` (DGS10=`5.04%`, Beta=`0.69`) | Near Growth `11.97%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `$153.52` | Peer Comps (`20.36x`) `$130.47` | Fwd P/E `$84.27` | Reverse-DCF Implied FCF CAGR `9.5%`
- **Target Bridge:** Quant Intrinsic `$122.75` → Qual Overlay `+0.0%` → News `+0.0%` = **`$122.75`**
- **Consensus Attribution:** More conservative than Street (-18.9% vs. $151.36) due to live DGS10=5.04% WACC (7.49%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `5.04x`, Rating `BB+`, Target `$122.75` (`-6.3%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `5.25x`, Rating `BB-`, Target `$106.79` (`-18.5%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `6.3x`, Rating `BB-`, Target `$88.38` (`-32.5%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `5.73x`, Rating `BB-`, Target `$95.75` (`-26.9%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `5.25x`, Rating `BB-`, Target `$114.16` (`-12.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-13`, accession `0001193125-26-051453`)
- Revenue `$8,790.1M` | EBITDA `$6,983.9M` (`79.45%`) | FCF `$5,008.4M` | Debt `$37,490.8M` | Cash `$2,290.2M` | Net Leverage `5.04x`

## 6. Provenance
- Model SHA-256: `8b7ad784bb3db45e4b354a071fcb073a8fdff9282d2574cb8b27499ed3502cef` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001045609.json
