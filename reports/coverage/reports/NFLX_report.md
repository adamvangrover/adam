# Netflix, Inc. (NFLX) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Telecom & Media | **SIC:** `7841` (Services-Video Tape Rental) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$63.03` | **ADAM Target `[CALCULATED]`:** `$65.32` (`+3.6%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$83.24` (`44` analysts)
- **Target Range (Bear / Base / Bull):** `$50.95` / `$65.32` / `$81.00`
- **4-Model Credit Arbitration:** ADAM `AA+` vs. S&P `A` / Moody's `A3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`2`, FRP=`1`, CICRA=`2`)
- **Model B (Altman Z''):** `13.91` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `9.74σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `46.0 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`AA+`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.63%` (DGS10=`5.04%`, Beta=`0.84`) | Near Growth `12.22%` | Terminal g `3.5%`
- **Method Outputs:** 10Y DCF `$70.12` | Peer Comps (`15.83x`) `$57.41` | Fwd P/E `$68.42` | Reverse-DCF Implied FCF CAGR `10.1%`
- **Target Bridge:** Quant Intrinsic `$65.32` → Qual Overlay `+0.0%` → News `+0.0%` = **`$65.32`**
- **Consensus Attribution:** More conservative than Street (-21.5% vs. $83.24) due to live DGS10=5.04% WACC (8.63%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.51x`, Rating `AA+`, Target `$65.32` (`+3.6%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.53x`, Rating `AA+`, Target `$56.83` (`-9.8%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.63x`, Rating `AA`, Target `$47.03` (`-25.4%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.57x`, Rating `AA+`, Target `$50.95` (`-19.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-01-23`, accession `0001065280-26-000034`)
- Revenue `$45,183.0M` | EBITDA `$13,660.0M` (`30.23%`) | FCF `$9,461.0M` | Debt `$15,132.4M` | Cash `$8,223.0M` | Net Leverage `0.51x`

## 6. Provenance
- Model SHA-256: `21e0712c0bcf76e6541243e8f3d279ede85e687cd73356dae08e78cfe39932fa` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001065280.json
