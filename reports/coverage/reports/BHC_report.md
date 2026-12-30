# Bausch Health Companies Inc. (BHC) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Health Care | **SIC:** `2834` (Pharmaceutical Preparations) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$8.52` | **ADAM Target `[CALCULATED]`:** `$6.52` (`-23.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$8.80` (`5` analysts)
- **Target Range (Bear / Base / Bull):** `$5.09` / `$6.52` / `$8.08`
- **4-Model Credit Arbitration:** ADAM `CCC-` vs. S&P `CCC` / Moody's `Caa2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`4`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `-0.04` (`DISTRESS`, Implied `B-`)
- **Model C (Merton / KMV):** Distance-to-Default `-1.28σ`, 1Y EDF `3400.0 bps`, Implied `CCC-`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `2204.0 bps` vs. Benchmark `1335.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `-2` → Altman `+0` → Cyclical `+0` → Secular `-1` → Policy/LMT `-1` → Qualitative `-2` → 8-K/News `+0` = **`CCC-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `10.54%` (DGS10=`5.04%`, Beta=`1.19`) | Near Growth `8.91%` | Terminal g `1.0%`
- **Method Outputs:** 10Y DCF `$0.00` | Peer Comps (`8.0x`) `$7.24` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$7.24` → Qual Overlay `-10.0%` → News `+0.0%` = **`$6.52`**
- **Consensus Attribution:** More conservative than Street (-25.9% vs. $8.80) due to live DGS10=5.04% WACC (10.54%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `6.01x`, Rating `CCC-`, Target `$6.52` (`-23.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `6.26x`, Rating `CCC-`, Target `$5.67` (`-33.5%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `7.51x`, Rating `CCC-`, Target `$4.69` (`-45.0%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `6.83x`, Rating `CCC-`, Target `$5.09` (`-40.3%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `6.68x`, Rating `CCC-`, Target `$5.61` (`-34.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-19`, accession `0000885590-26-000023`)
- Revenue `$10,266.0M` | EBITDA `$3,021.0M` (`29.43%`) | FCF `$1,003.0M` | Debt `$20,637.0M` | Cash `$2,485.0M` | Net Leverage `6.01x`

## 6. Provenance
- Model SHA-256: `d7fd2c10a53256d42c6fd32dd4617e3a0f8ec0e7d4ff802a34394a2355c45c6c` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000885590.json
