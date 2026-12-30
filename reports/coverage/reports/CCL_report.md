# Carnival Corp Ltd. (CCL) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Discretionary | **SIC:** `4400` (Water Transportation) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$29.81` | **ADAM Target `[CALCULATED]`:** `$32.46` (`+8.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$36.30` (`27` analysts)
- **Target Range (Bear / Base / Bull):** `$25.32` / `$32.46` / `$40.25`
- **4-Model Credit Arbitration:** ADAM `BBB-` vs. S&P `BB` / Moody's `Ba3` (`RISING_STAR_CANDIDATE`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB` (BRP=`4`, FRP=`4`, CICRA=`4`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `3.66σ`, 1Y EDF `55.0 bps`, Implied `BBB`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `71.2 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB` → Merton `+1` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+1` → Qualitative `+1` → 8-K/News `+0` = **`BBB-`** (Confidence: `MEDIUM`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `10.86%` (DGS10=`5.04%`, Beta=`1.71`) | Near Growth `14.0%` | Terminal g `2.0%`
- **Method Outputs:** 10Y DCF `$21.44` | Peer Comps (`9.22x`) `$39.47` | Fwd P/E `$32.54` | Reverse-DCF Implied FCF CAGR `18.3%`
- **Target Bridge:** Quant Intrinsic `$31.15` → Qual Overlay `+4.0%` → News `+0.2%` = **`$32.46`**
- **Consensus Attribution:** Aligned with Street consensus (-10.6% vs. mean $36.30).

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `3.27x`, Rating `BBB-`, Target `$32.46` (`+8.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `3.4x`, Rating `BBB-`, Target `$28.24` (`-5.3%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `4.08x`, Rating `BB+`, Target `$23.37` (`-21.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `3.71x`, Rating `BB+`, Target `$25.32` (`-15.1%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `3.98x`, Rating `BB+`, Target `$24.67` (`-17.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-11-30` (filed `2026-01-27`, accession `0000815097-26-000007`)
- Revenue `$26,622.0M` | EBITDA `$7,273.0M` (`27.32%`) | FCF `$2,607.0M` | Debt `$24,559.0M` | Cash `$806.0M` | Net Leverage `3.27x`

## 6. Provenance
- Model SHA-256: `cab790f04291adbe81abdf858edf0e261fd1d92e3e0666fe672a6ca64b46df91` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000815097.json
