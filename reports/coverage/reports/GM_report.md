# GENERAL MOTORS COMPANY (GM) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Autos & Mobility | **SIC:** `3711` (Motor Vehicles & Passenger Car Bodies) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED_CAPTIVE_FINANCE`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `OUTPERFORM` | **Live Price `[OBSERVED]`:** `$90.62` | **ADAM Target `[CALCULATED]`:** `$155.99` (`+72.1%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$103.33` (`24` analysts)
- **Target Range (Bear / Base / Bull):** `$121.67` / `$155.99` / `$193.43`
- **4-Model Credit Arbitration:** ADAM `BB-` vs. S&P `BBB` / Moody's `Baa2` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `ASYMMETRIC_HY_DELEVERAGING_OPTION` — High-yield/leveraged equity offers torque if deleveraging succeeds, but credit tail risk remains elevated.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB` (BRP=`4`, FRP=`4`, CICRA=`4`)
- **Model B (Altman Z''):** `1.25` (`GREY`, Implied `B+`)
- **Model C (Merton / KMV):** Distance-to-Default `4.96σ`, 1Y EDF `26.0 bps`, Implied `A-`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `262.8 bps` vs. Benchmark `205.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB` → Merton `+1` → Altman `+0` → Qualitative `+0` → 8-K/News `-2` = **`BB-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.58%` (DGS10=`5.04%`, Beta=`1.15`) | Near Growth `4.08%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `$331.11` | Peer Comps (`7.66x`) `$132.91` | Fwd P/E `$131.14` | Reverse-DCF Implied FCF CAGR `-20.4%`
- **Target Bridge:** Quant Intrinsic `$151.45` → Qual Overlay `+3.0%` → News `+0.0%` = **`$155.99`**
- **Consensus Attribution:** More constructive than Street (+51.0% vs. $103.33) driven by 10Y FCF compounding and peer-multiple rerating potential.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.44x`, Rating `BB-`, Target `$155.99` (`+72.1%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.46x`, Rating `BB-`, Target `$135.71` (`+49.8%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.55x`, Rating `B+`, Target `$112.31` (`+23.9%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.5x`, Rating `BB-`, Target `$121.67` (`+34.3%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-01-27`, accession `0001467858-26-000013`)
- Revenue `$167,971.0M` | EBITDA `$14,889.0M` (`8.86%`) | FCF `$17,564.0M` | Debt `$36,840.7M` | Cash `$30,245.0M` | Net Leverage `0.44x`

## 6. Provenance
- Model SHA-256: `c5d4d13d266d2bd7ecd0778104314cb8d66927f2eeac1fdd1d1e9db6e0bca43d` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001467858.json
