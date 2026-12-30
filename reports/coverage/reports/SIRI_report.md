# SIRIUS XM HOLDINGS INC. (SIRI) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Telecom & Media | **SIC:** `4832` (Radio Broadcasting Stations) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$33.56` | **ADAM Target `[CALCULATED]`:** `$22.28` (`-33.6%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$34.31` (`13` analysts)
- **Target Range (Bear / Base / Bull):** `$17.38` / `$22.28` / `$27.63`
- **4-Model Credit Arbitration:** ADAM `BB-` vs. S&P `BB` / Moody's `Ba3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB-` (BRP=`4`, FRP=`5`, CICRA=`3`)
- **Model B (Altman Z''):** `2.01` (`GREY`, Implied `BB-`)
- **Model C (Merton / KMV):** Distance-to-Default `5.13σ`, 1Y EDF `18.0 bps`, Implied `A`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `262.8 bps` vs. Benchmark `205.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB-` → Merton `+1` → Altman `+0` → Qualitative `-1` → 8-K/News `+0` = **`BB-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.61%` (DGS10=`5.04%`, Beta=`0.71`) | Near Growth `-0.99%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `$27.09` | Peer Comps (`7.71x`) `$15.86` | Fwd P/E `$28.16` | Reverse-DCF Implied FCF CAGR `1.2%`
- **Target Bridge:** Quant Intrinsic `$23.70` → Qual Overlay `-6.0%` → News `+0.0%` = **`$22.28`**
- **Consensus Attribution:** More conservative than Street (-35.1% vs. $34.31) due to live DGS10=5.04% WACC (7.61%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `4.81x`, Rating `BB-`, Target `$22.28` (`-33.6%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `5.01x`, Rating `B`, Target `$19.38` (`-42.3%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `6.02x`, Rating `B`, Target `$16.04` (`-52.2%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `5.47x`, Rating `B`, Target `$17.38` (`-48.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-05`, accession `0000908937-26-000006`)
- Revenue `$8,558.0M` | EBITDA `$1,893.0M` (`22.12%`) | FCF `$1,245.0M` | Debt `$9,323.0M` | Cash `$210.0M` | Net Leverage `4.81x`

## 6. Provenance
- Model SHA-256: `25e0d67d54b3b3d930f47082d4cc83c976850b9885b83413c25e8f394512eb75` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000908937.json
