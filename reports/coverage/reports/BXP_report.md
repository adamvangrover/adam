# BXP, INC. (BXP) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Real Estate | **SIC:** `6798` (Real Estate Investment Trusts) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$62.85` | **ADAM Target `[CALCULATED]`:** `$21.75` (`-65.4%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$71.80` (`20` analysts)
- **Target Range (Bear / Base / Bull):** `$16.96` / `$21.75` / `$26.97`
- **4-Model Credit Arbitration:** ADAM `CCC` vs. S&P `BBB` / Moody's `Baa2` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B-` (BRP=`5`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `0.62` (`DISTRESS`, Implied `B`)
- **Model C (Merton / KMV):** Distance-to-Default `4.97σ`, 1Y EDF `26.0 bps`, Implied `A-`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `1584.0 bps` vs. Benchmark `1335.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B-` → Merton `+0` → Altman `+0` → Cyclical `-1` → Secular `-1` → Policy/LMT `+0` → Qualitative `-2` → 8-K/News `+0` = **`CCC`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `7.76%` (DGS10=`5.04%`, Beta=`0.9`) | Near Growth `4.58%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `$42.23` | Peer Comps (`15.81x`) `$15.43` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$23.14` → Qual Overlay `-6.0%` → News `+0.0%` = **`$21.75`**
- **Consensus Attribution:** More conservative than Street (-69.7% vs. $71.80) due to live DGS10=5.04% WACC (7.76%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `8.7x`, Rating `CCC`, Target `$21.75` (`-65.4%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `9.07x`, Rating `CCC-`, Target `$18.92` (`-69.9%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `10.88x`, Rating `CCC-`, Target `$15.66` (`-75.1%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `9.89x`, Rating `CCC-`, Target `$16.96` (`-73.0%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `9.07x`, Rating `CCC-`, Target `$20.23` (`-67.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-27`, accession `0001037540-26-000006`)
- Revenue `$3,482.3M` | EBITDA `$1,820.2M` (`52.27%`) | FCF `$1,194.3M` | Debt `$17,325.7M` | Cash `$1,481.6M` | Net Leverage `8.7x`

## 6. Provenance
- Model SHA-256: `adcda5826b1ebfdb80f98470e6178f329b8ea192dbe44dfce5392f8b55fc6e2c` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001037540.json
