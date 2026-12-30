# CAESARS ENTERTAINMENT, INC. (CZR) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Travel & Gaming | **SIC:** `7011` (Hotels & Motels) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$29.87` | **ADAM Target `[CALCULATED]`:** `$21.05` (`-29.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$31.27` (`15` analysts)
- **Target Range (Bear / Base / Bull):** `$16.42` / `$21.05` / `$26.10`
- **4-Model Credit Arbitration:** ADAM `B-` vs. S&P `B+` / Moody's `B1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`4`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `0.2` (`DISTRESS`, Implied `B-`)
- **Model C (Merton / KMV):** Distance-to-Default `3.13σ`, 1Y EDF `85.0 bps`, Implied `BBB-`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `698.4 bps` vs. Benchmark `393.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `+0` → Altman `+0` → Qualitative `-1` → 8-K/News `+0` = **`B-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `8.08%` (DGS10=`5.04%`, Beta=`0.98`) | Near Growth `2.25%` | Terminal g `1.8%`
- **Method Outputs:** 10Y DCF `$0.00` | Peer Comps (`8.64x`) `$22.04` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$22.04` → Qual Overlay `-5.0%` → News `+0.5%` = **`$21.05`**
- **Consensus Attribution:** More conservative than Street (-32.7% vs. $31.27) due to live DGS10=5.04% WACC (8.08%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `7.61x`, Rating `B-`, Target `$21.05` (`-29.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `7.92x`, Rating `CCC`, Target `$18.31` (`-38.7%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `9.51x`, Rating `CCC`, Target `$15.16` (`-49.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `8.64x`, Rating `CCC`, Target `$16.42` (`-45.0%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-17`, accession `0001590895-26-000011`)
- Revenue `$11,486.0M` | EBITDA `$3,275.0M` (`28.51%`) | FCF `$497.0M` | Debt `$25,809.0M` | Cash `$900.1M` | Net Leverage `7.61x`

## 6. Provenance
- Model SHA-256: `db950c0b5ec9002cada72d6399c0a5a00da102a70003bc2b93a67621476bd302` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001590895.json
