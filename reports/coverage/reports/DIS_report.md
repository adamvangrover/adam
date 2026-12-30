# WALT DISNEY CO/ (DIS) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Telecom & Media | **SIC:** `7990` (Services-Miscellaneous Amusement & Recreation) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$135.50` | **ADAM Target `[CALCULATED]`:** `$135.95` (`+0.3%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$139.90` (`32` analysts)
- **Target Range (Bear / Base / Bull):** `$106.04` / `$135.95` / `$168.58`
- **4-Model Credit Arbitration:** ADAM `AA` vs. S&P `A` / Moody's `A2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA-` (BRP=`2`, FRP=`2`, CICRA=`3`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `9.54σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `46.8 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA-` → Merton `+1` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`AA`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.09%` (DGS10=`5.04%`, Beta=`0.82`) | Near Growth `10.15%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$142.33` | Peer Comps (`10.96x`) `$155.11` | Fwd P/E `$108.37` | Reverse-DCF Implied FCF CAGR `9.3%`
- **Target Bridge:** Quant Intrinsic `$135.27` → Qual Overlay `+0.0%` → News `+0.5%` = **`$135.95`**
- **Consensus Attribution:** Aligned with Street consensus (-2.8% vs. mean $139.90).

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `1.61x`, Rating `AA`, Target `$135.95` (`+0.3%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `1.68x`, Rating `AA`, Target `$118.28` (`-12.7%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `2.02x`, Rating `AA-`, Target `$97.88` (`-27.8%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `1.83x`, Rating `AA`, Target `$106.04` (`-21.7%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-10-03` (filed `2026-11-17`, accession `0001744489-26-000066`)
- Revenue `$102,344.0M` | EBITDA `$25,333.0M` (`24.75%`) | FCF `$10,572.0M` | Debt `$47,584.0M` | Cash `$6,679.0M` | Net Leverage `1.61x`

## 6. Provenance
- Model SHA-256: `dfadfff545ff0c715da80c599af6f6ad12dbce41735232083631eca0d613cb61` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001744489.json
