# The Goldman Sachs Group, Inc. (GS) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Financials & Alts | **SIC:** `6211` (Security Brokers, Dealers & Flotation Companies) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$813.62` | **ADAM Target `[CALCULATED]`:** `$623.80` (`-23.3%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `n/a` (`0` analysts)
- **Target Range (Bear / Base / Bull):** `$486.56` / `$623.80` / `$773.51`
- **4-Model Credit Arbitration:** ADAM `A` vs. S&P `BBB+` / Moody's `A2` (`CONSTRUCTIVE_VS_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `A` (BRP=`2`, FRP=`3`, CICRA=`3`)
- **Model B (Altman Z''):** `None` (`N/A_FINANCIAL`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `4.08σ`, 1Y EDF `38.0 bps`, Implied `BBB+`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `50.2 bps` vs. Benchmark `96.0 bps` | Covenant Gate `N/A_FINANCIAL`
- **Rating Bridge:** `A` → Merton `+0` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`A`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `FINANCIALS_EXCESS_RETURN_PB_AND_FWD_PE` | WACC `7.21%` (DGS10=`5.04%`, Beta=`1.42`) | Near Growth `7.16%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$545.59` | Peer Comps (`13.18x`) `$714.60` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$630.10` → Qual Overlay `+0.0%` → News `-1.0%` = **`$623.80`**
- **Consensus Attribution:** No live Street target consensus available; standalone intrinsic model.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `A`, Target `$623.80` (`-23.3%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `A`, Target `$542.71` (`-33.3%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `A-`, Target `$449.14` (`-44.8%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `A`, Target `$486.56` (`-40.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-25`, accession `0000886982-26-000091`)
- Revenue `$58,283.0M` | EBITDA `$24,034.0M` (`41.24%`) | FCF `$-47,218.0M` | Debt `$444,816.0M` | Cash `$176,767.0M` | Net Leverage `11.15x`

## 6. Provenance
- Model SHA-256: `909f35801ad00256b8897c1a9d8d8264a3bbef226797044b7abc848b219de012` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000886982.json
