# MGM Resorts International (MGM) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Discretionary | **SIC:** `7011` (Hotels & Motels) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$32.56` | **ADAM Target `[CALCULATED]`:** `$11.18` (`-65.7%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$36.95` (`19` analysts)
- **Target Range (Bear / Base / Bull):** `$8.72` / `$11.18` / `$13.86`
- **4-Model Credit Arbitration:** ADAM `B-` vs. S&P `BB-` / Moody's `Ba3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`4`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `0.73` (`DISTRESS`, Implied `B`)
- **Model C (Merton / KMV):** Distance-to-Default `3.06σ`, 1Y EDF `85.0 bps`, Implied `BBB-`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `698.4 bps` vs. Benchmark `391.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `+0` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+0` → Qualitative `-1` → 8-K/News `+0` = **`B-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `7.57%` (DGS10=`5.04%`, Beta=`1.07`) | Near Growth `4.62%` | Terminal g `2.0%`
- **Method Outputs:** 10Y DCF `$12.67` | Peer Comps (`8.89x`) `$9.15` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$10.91` → Qual Overlay `+2.0%` → News `+0.5%` = **`$11.18`**
- **Consensus Attribution:** More conservative than Street (-69.7% vs. $36.95) due to live DGS10=5.04% WACC (7.57%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `13.54x`, Rating `B-`, Target `$11.18` (`-65.7%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `14.1x`, Rating `CCC`, Target `$9.73` (`-70.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `16.92x`, Rating `CCC`, Target `$8.05` (`-75.3%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `15.38x`, Rating `CCC`, Target `$8.72` (`-73.2%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `15.04x`, Rating `CCC`, Target `$9.61` (`-70.5%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-11`, accession `0000789570-26-000018`)
- Revenue `$17,537.7M` | EBITDA `$2,019.6M` (`11.52%`) | FCF `$1,460.5M` | Debt `$29,731.1M` | Cash `$2,396.0M` | Net Leverage `13.54x`

## 6. Provenance
- Model SHA-256: `f98c685d59c8167b1d86fc3d5357e6b9a874e235ef07330de31a3ea1a665f14a` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000789570.json
