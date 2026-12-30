# MGM Resorts International (MGM) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Travel & Gaming | **SIC:** `7011` (Hotels & Motels) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$33.09` | **ADAM Target `[CALCULATED]`:** `$11.24` (`-66.0%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$36.95` (`19` analysts)
- **Target Range (Bear / Base / Bull):** `$8.77` / `$11.24` / `$13.94`
- **4-Model Credit Arbitration:** ADAM `B` vs. S&P `BB-` / Moody's `Ba3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`4`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `0.74` (`DISTRESS`, Implied `B`)
- **Model C (Merton / KMV):** Distance-to-Default `3.06σ`, 1Y EDF `85.0 bps`, Implied `BBB-`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `552.8 bps` vs. Benchmark `393.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `+0` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`B`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `7.57%` (DGS10=`5.04%`, Beta=`1.06`) | Near Growth `4.62%` | Terminal g `2.0%`
- **Method Outputs:** 10Y DCF `$12.67` | Peer Comps (`8.83x`) `$9.15` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$10.91` → Qual Overlay `+2.0%` → News `+1.0%` = **`$11.24`**
- **Consensus Attribution:** More conservative than Street (-69.6% vs. $36.95) due to live DGS10=5.04% WACC (7.57%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `13.54x`, Rating `B`, Target `$11.24` (`-66.0%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `14.1x`, Rating `CCC+`, Target `$9.78` (`-70.4%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `16.92x`, Rating `CCC+`, Target `$8.09` (`-75.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `15.38x`, Rating `CCC+`, Target `$8.77` (`-73.5%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-11`, accession `0000789570-26-000018`)
- Revenue `$17,537.7M` | EBITDA `$2,019.6M` (`11.52%`) | FCF `$1,460.5M` | Debt `$29,731.1M` | Cash `$2,396.0M` | Net Leverage `13.54x`

## 6. Provenance
- Model SHA-256: `c72df7ee97278a323412b51a6d3cb60293f6c2ff91c819f5ac57863652ac0084` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000789570.json
