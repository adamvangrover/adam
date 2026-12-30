# Oracle Corporation (ORCL) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Technology & AI | **SIC:** `7372` (Services-Prepackaged Software) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `OUTPERFORM` | **Live Price `[OBSERVED]`:** `$115.26` | **ADAM Target `[CALCULATED]`:** `$171.05` (`+48.4%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$204.25` (`41` analysts)
- **Target Range (Bear / Base / Bull):** `$133.42` / `$171.05` / `$212.10`
- **4-Model Credit Arbitration:** ADAM `BB+` vs. S&P `BBB` / Moody's `Baa2` (`FALLEN_ANGEL_RISK`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB-` (BRP=`2`, FRP=`5`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `3.37σ`, 1Y EDF `85.0 bps`, Implied `BBB-`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `186.2 bps` vs. Benchmark `205.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB-` → Merton `+0` → Altman `+0` → Qualitative `-1` → 8-K/News `+0` = **`BB+`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `10.51%` (DGS10=`5.04%`, Beta=`1.64`) | Near Growth `24.0%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `$116.90` | Peer Comps (`17.24x`) `$158.65` | Fwd P/E `$215.48` | Reverse-DCF Implied FCF CAGR `23.7%`
- **Target Bridge:** Quant Intrinsic `$163.68` → Qual Overlay `+4.0%` → News `+0.5%` = **`$171.05`**
- **Consensus Attribution:** More conservative than Street (-16.3% vs. $204.25) due to live DGS10=5.04% WACC (10.51%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `3.39x`, Rating `BB+`, Target `$171.05` (`+48.4%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `3.53x`, Rating `BB`, Target `$148.81` (`+29.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `4.24x`, Rating `BB`, Target `$123.16` (`+6.9%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `3.85x`, Rating `BB`, Target `$133.42` (`+15.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-05-31` (filed `2026-06-22`, accession `0001193125-26-277521`)
- Revenue `$67,357.0M` | EBITDA `$28,229.0M` (`41.91%`) | FCF `$-23,686.0M` | Debt `$129,541.0M` | Cash `$33,884.0M` | Net Leverage `3.39x`

## 6. Provenance
- Model SHA-256: `d1dd7856c33797160f503785441b48ca632f5f82ce14b0d83aa6aa017771ca75` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001341439.json
