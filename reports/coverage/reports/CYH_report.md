# COMMUNITY HEALTH SYSTEMS, INC. (CYH) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Health Care | **SIC:** `8062` (Services-General Medical & Surgical Hospitals, NEC) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$1.38` | **ADAM Target `[CALCULATED]`:** `$1.05` (`-23.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$2.41` (`8` analysts)
- **Target Range (Bear / Base / Bull):** `$0.82` / `$1.05` / `$1.30`
- **4-Model Credit Arbitration:** ADAM `CCC-` vs. S&P `CCC+` / Moody's `Caa2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`4`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `0.39` (`DISTRESS`, Implied `B-`)
- **Model C (Merton / KMV):** Distance-to-Default `-2.74σ`, 1Y EDF `3400.0 bps`, Implied `CCC-`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `2204.0 bps` vs. Benchmark `1335.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `-2` → Altman `+0` → Cyclical `+0` → Secular `-1` → Policy/LMT `-1` → Qualitative `-2` → 8-K/News `+0` = **`CCC-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `10.44%` (DGS10=`5.04%`, Beta=`1.31`) | Near Growth `-4.0%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `$0.00` | Peer Comps (`8.32x`) `$1.17` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$1.17` → Qual Overlay `-10.0%` → News `-0.5%` = **`$1.05`**
- **Consensus Attribution:** More conservative than Street (-56.5% vs. $2.41) due to live DGS10=5.04% WACC (10.44%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `7.68x`, Rating `CCC-`, Target `$1.05` (`-23.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `8.0x`, Rating `CCC-`, Target `$0.91` (`-34.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `9.6x`, Rating `CCC-`, Target `$0.76` (`-44.9%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `8.73x`, Rating `CCC-`, Target `$0.82` (`-40.6%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `8.53x`, Rating `CCC-`, Target `$0.90` (`-34.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-19`, accession `0001193125-26-059509`)
- Revenue `$12,485.0M` | EBITDA `$1,228.0M` (`9.84%`) | FCF `$208.0M` | Debt `$9,586.0M` | Cash `$155.0M` | Net Leverage `7.68x`

## 6. Provenance
- Model SHA-256: `aae708256583e3bd1f11d95241973cf7cad70aa3189f3b1d9efc0f0a45699ae4` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001108109.json
