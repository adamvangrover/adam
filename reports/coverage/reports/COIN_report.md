# Coinbase Global, Inc. (COIN) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Financials & Alts | **SIC:** `6199` (Finance Services) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$96.40` | **ADAM Target `[CALCULATED]`:** `$47.71` (`-50.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$167.02` (`35` analysts)
- **Target Range (Bear / Base / Bull):** `$37.21` / `$47.71` / `$59.16`
- **4-Model Credit Arbitration:** ADAM `BB-` vs. S&P `BB-` / Moody's `Ba3` (`IN_LINE_WITH_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B+` (BRP=`5`, FRP=`4`, CICRA=`4`)
- **Model B (Altman Z''):** `5.26` (`SAFE`, Implied `BBB+`)
- **Model C (Merton / KMV):** Distance-to-Default `2.92σ`, 1Y EDF `135.0 bps`, Implied `BB+`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `262.8 bps` vs. Benchmark `205.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B+` → Merton `+1` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`BB-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `13.48%` (DGS10=`5.04%`, Beta=`2.27`) | Near Growth `-1.6%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `$99.23` | Peer Comps (`15.78x`) `$31.68` | Fwd P/E `$40.63` | Reverse-DCF Implied FCF CAGR `-2.3%`
- **Target Bridge:** Quant Intrinsic `$45.22` → Qual Overlay `+5.0%` → News `+0.5%` = **`$47.71`**
- **Consensus Attribution:** More conservative than Street (-71.4% vs. $167.02) due to live DGS10=5.04% WACC (13.48%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `-10.58x`, Rating `BB-`, Target `$47.71` (`-50.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `-11.02x`, Rating `BB-`, Target `$41.51` (`-56.9%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `-13.23x`, Rating `B`, Target `$34.35` (`-64.4%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `-12.03x`, Rating `B`, Target `$37.21` (`-61.4%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-12`, accession `0001679788-26-000015`)
- Revenue `$5,441.4M` | EBITDA `$271.5M` (`4.99%`) | FCF `$2,423.4M` | Debt `$5,947.8M` | Cash `$8,820.9M` | Net Leverage `-10.58x`

## 6. Provenance
- Model SHA-256: `bc1210cee6155fbd9332a9b9741f0a427136f814686d943e993e71e5f2ac0594` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001679788.json
