# CARVANA CO. (CVNA) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Autos & Mobility | **SIC:** `5500` (Retail-Auto Dealers & Gasoline Stations) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$79.76` | **ADAM Target `[CALCULATED]`:** `$34.23` (`-57.1%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$82.45` (`22` analysts)
- **Target Range (Bear / Base / Bull):** `$26.70` / `$34.23` / `$42.45`
- **4-Model Credit Arbitration:** ADAM `BB+` vs. S&P `B+` / Moody's `B2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB` (BRP=`4`, FRP=`4`, CICRA=`4`)
- **Model B (Altman Z''):** `10.16` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `5.16σ`, 1Y EDF `18.0 bps`, Implied `A`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `186.2 bps` vs. Benchmark `205.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB` → Merton `+1` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`BB+`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `13.16%` (DGS10=`5.04%`, Beta=`1.91`) | Near Growth `14.0%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `$17.50` | Peer Comps (`15.13x`) `$41.95` | Fwd P/E `$37.41` | Reverse-DCF Implied FCF CAGR `47.4%`
- **Target Bridge:** Quant Intrinsic `$32.29` → Qual Overlay `+5.0%` → News `+1.0%` = **`$34.23`**
- **Consensus Attribution:** More conservative than Street (-58.5% vs. $82.45) due to live DGS10=5.04% WACC (13.16%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `1.13x`, Rating `BB+`, Target `$34.23` (`-57.1%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `1.18x`, Rating `BB+`, Target `$29.78` (`-62.7%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `1.41x`, Rating `BB`, Target `$24.65` (`-69.1%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `1.28x`, Rating `BB+`, Target `$26.70` (`-66.5%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-18`, accession `0001690820-26-000009`)
- Revenue `$20,322.0M` | EBITDA `$1,881.0M` (`9.26%`) | FCF `$889.0M` | Debt `$5,176.0M` | Cash `$3,049.0M` | Net Leverage `1.13x`

## 6. Provenance
- Model SHA-256: `133f2ed66f2ecf59f5a011c127e745f3ca28c54a32fbc61cd9b0a11dedd13d0c` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001690820.json
