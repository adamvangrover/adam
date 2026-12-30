# Rivian Automotive, Inc. / DE (RIVN) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Autos & Mobility | **SIC:** `3711` (Motor Vehicles & Passenger Car Bodies) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$12.80` | **ADAM Target `[CALCULATED]`:** `$0.62` (`-95.2%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$17.79` (`26` analysts)
- **Target Range (Bear / Base / Bull):** `$0.48` / `$0.62` / `$0.77`
- **4-Model Credit Arbitration:** ADAM `CCC-` vs. S&P `B-` / Moody's `B3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `CCC` (BRP=`6`, FRP=`6`, CICRA=`5`)
- **Model B (Altman Z''):** `-3.75` (`DISTRESS`, Implied `CCC+`)
- **Model C (Merton / KMV):** Distance-to-Default `3.63σ`, 1Y EDF `55.0 bps`, Implied `BBB`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `2204.0 bps` vs. Benchmark `1339.0 bps` | Covenant Gate `HOLD_NEGATIVE_EBITDA`
- **Rating Bridge:** `CCC` → Merton `+0` → Altman `+0` → Qualitative `-1` → 8-K/News `+0` = **`CCC-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `12.1%` (DGS10=`5.04%`, Beta=`1.79`) | Near Growth `14.0%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `n/a` | Peer Comps (`9.93x`) `$0.65` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$0.65` → Qual Overlay `-5.0%` → News `+0.0%` = **`$0.62`**
- **Consensus Attribution:** More conservative than Street (-96.5% vs. $17.79) due to live DGS10=5.04% WACC (12.1%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `CCC-`, Target `$0.62` (`-95.2%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `CCC-`, Target `$0.54` (`-95.8%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `CCC-`, Target `$0.45` (`-96.5%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `CCC-`, Target `$0.48` (`-96.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-12`, accession `0001874178-26-000008`)
- Revenue `$5,387.0M` | EBITDA `$-2,548.0M` (`-47.3%`) | FCF `$-2,489.0M` | Debt `$4,446.0M` | Cash `$5,502.0M` | Net Leverage `Nonex`

## 6. Provenance
- Model SHA-256: `bab7d932df6836ed2500f7cee3f46ca2da1135d209a1daa62aa70397ef627b6a` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001874178.json
