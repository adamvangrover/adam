# Carnival Corp Ltd. (CCL) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Travel & Gaming | **SIC:** `4400` (Water Transportation) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$29.85` | **ADAM Target `[CALCULATED]`:** `$31.77` (`+6.4%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `n/a` (`0` analysts)
- **Target Range (Bear / Base / Bull):** `$24.78` / `$31.77` / `$39.39`
- **4-Model Credit Arbitration:** ADAM `BBB-` vs. S&P `BB` / Moody's `Ba3` (`RISING_STAR_CANDIDATE`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB` (BRP=`4`, FRP=`4`, CICRA=`4`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `3.67σ`, 1Y EDF `55.0 bps`, Implied `BBB`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `71.2 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB` → Merton `+1` → Altman `+0` → Qualitative `+1` → 8-K/News `+0` = **`BBB-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `10.87%` (DGS10=`5.04%`, Beta=`1.71`) | Near Growth `14.0%` | Terminal g `2.0%`
- **Method Outputs:** 10Y DCF `$21.55` | Peer Comps (`9.16x`) `$39.13` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `18.3%`
- **Target Bridge:** Quant Intrinsic `$30.34` → Qual Overlay `+4.0%` → News `+0.7%` = **`$31.77`**
- **Consensus Attribution:** No live Street target consensus available; standalone intrinsic model.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `3.21x`, Rating `BBB-`, Target `$31.77` (`+6.4%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `3.34x`, Rating `BBB-`, Target `$27.64` (`-7.4%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `4.01x`, Rating `BB+`, Target `$22.87` (`-23.4%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `3.65x`, Rating `BB+`, Target `$24.78` (`-17.0%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-11-30` (filed `2026-01-27`, accession `0000815097-26-000007`)
- Revenue `$26,622.0M` | EBITDA `$7,273.0M` (`27.32%`) | FCF `$2,607.0M` | Debt `$24,559.0M` | Cash `$1,220.0M` | Net Leverage `3.21x`

## 6. Provenance
- Model SHA-256: `4cdb62b5be61523769db89fb95b1167ec6d6deda7db3305158aec319b5f91310` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000815097.json
