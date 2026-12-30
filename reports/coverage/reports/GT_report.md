# THE GOODYEAR TIRE & RUBBER COMPANY (GT) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Autos & Mobility | **SIC:** `3011` (Tires & Inner Tubes) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$2.95` | **ADAM Target `[CALCULATED]`:** `$2.31` (`-21.7%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$4.65` (`6` analysts)
- **Target Range (Bear / Base / Bull):** `$1.80` / `$2.31` / `$2.86`
- **4-Model Credit Arbitration:** ADAM `CCC-` vs. S&P `B+` / Moody's `B1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B-` (BRP=`5`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `0.79` (`DISTRESS`, Implied `B`)
- **Model C (Merton / KMV):** Distance-to-Default `-0.12σ`, 1Y EDF `2300.0 bps`, Implied `CCC`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `2204.0 bps` vs. Benchmark `1339.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B-` → Merton `-2` → Altman `+0` → Qualitative `-1` → 8-K/News `+0` = **`CCC-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `8.02%` (DGS10=`5.04%`, Beta=`1.15`) | Near Growth `-3.26%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `n/a` | Peer Comps (`7.33x`) `$2.51` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$2.51` → Qual Overlay `-8.0%` → News `+0.0%` = **`$2.31`**
- **Consensus Attribution:** More conservative than Street (-50.3% vs. $4.65) due to live DGS10=5.04% WACC (8.02%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `6.81x`, Rating `CCC-`, Target `$2.31` (`-21.7%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `7.09x`, Rating `CCC-`, Target `$2.01` (`-31.9%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `8.51x`, Rating `CCC-`, Target `$1.66` (`-43.7%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `7.74x`, Rating `CCC-`, Target `$1.80` (`-39.0%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-10`, accession `0001628280-26-006708`)
- Revenue `$18,280.0M` | EBITDA `$912.0M` (`4.99%`) | FCF `$-30.0M` | Debt `$7,020.0M` | Cash `$812.0M` | Net Leverage `6.81x`

## 6. Provenance
- Model SHA-256: `fb77a258743f446e431b6ecce9f01ff2015a4a65ad3b4596ce8d23c64403e1be` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000042582.json
