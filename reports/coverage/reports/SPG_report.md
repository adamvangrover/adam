# SIMON PROPERTY GROUP, INC. (SPG) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Real Estate | **SIC:** `6798` (Real Estate Investment Trusts) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$223.39` | **ADAM Target `[CALCULATED]`:** `$156.61` (`-29.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$243.55` (`19` analysts)
- **Target Range (Bear / Base / Bull):** `$122.16` / `$156.61` / `$194.20`
- **4-Model Credit Arbitration:** ADAM `BB` vs. S&P `A-` / Moody's `A3` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB-` (BRP=`4`, FRP=`5`, CICRA=`3`)
- **Model B (Altman Z''):** `2.35` (`GREY`, Implied `BB`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `217.8 bps` vs. Benchmark `204.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB-` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`BB`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.83%` (DGS10=`5.04%`, Beta=`1.05`) | Near Growth `9.83%` | Terminal g `2.2%`
- **Method Outputs:** 10Y DCF `$152.75` | Peer Comps (`16.13x`) `$183.32` | Fwd P/E `$129.10` | Reverse-DCF Implied FCF CAGR `15.6%`
- **Target Bridge:** Quant Intrinsic `$155.06` → Qual Overlay `+0.0%` → News `+1.0%` = **`$156.61`**
- **Consensus Attribution:** More conservative than Street (-35.7% vs. $243.55) due to live DGS10=5.04% WACC (8.83%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `4.87x`, Rating `BB`, Target `$156.61` (`-29.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `5.07x`, Rating `B+`, Target `$136.25` (`-39.0%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `6.09x`, Rating `B+`, Target `$112.76` (`-49.5%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `5.53x`, Rating `B+`, Target `$122.16` (`-45.3%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `5.07x`, Rating `B+`, Target `$145.65` (`-34.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-25`, accession `0001104659-26-019419`)
- Revenue `$6,364.5M` | EBITDA `$4,601.8M` (`72.3%`) | FCF `$3,202.2M` | Debt `$22,975.8M` | Cash `$569.9M` | Net Leverage `4.87x`

## 6. Provenance
- Model SHA-256: `79bb725ce974b5871c052e7068a244db3e9afcd4d84be944cfe69e406d5f18ae` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001063761.json
