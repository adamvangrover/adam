---
name: graph-credit-contagion
description: Corporate hierarchy mapping, Liability Management Transaction (LMT) priming trees, Catala/Z3 covenant default-logic verification, FINOS CDM credit-event mapping, supply-chain counterparty networks, and Graph Neural Network (GNN) credit contagion modeling under Multiplicative Safety Gating (Layer 0 x Layer 1). Use when analyzing parent-subsidiary debt stacks, unrestricted subsidiary drop-downs, non-pro-rata uptier exchanges, or multi-obligor default cascades.
---
# Graph Credit Contagion & LMT Priming Engine

Institutional network topology, Catala/Z3 symbolic covenant verification, and structural subordination modeling framework for corporate debt stacks, Liability Management Transactions (LMTs), and systemic counterparty contagion.

## Summary

The Graph Credit Contagion & LMT Priming Engine models legal entity hierarchies, collateral pledge boundaries, FINOS Common Domain Model (CDM) credit events, and inter-company trade/syndicate networks as directed heterogeneous graphs. It compiles Credit Agreement Article I definitions and Section 7.02 negative covenant exceptions using Catala default logic, proves Absolute Priority Rule (APR) monotonicity, and enforces a Multiplicative Safety Gate (`Final Score = Layer 0 * Layer 1`).

## When to Use

- Mapping complex corporate organizational charts (HoldCo, OpCo, Restricted vs. Unrestricted Subsidiaries) onto FINOS CDM and FIBO schemas.
- Quantifying First-Lien recovery dilution from Liability Management Transactions (J.Crew IP drop-downs, Serta non-pro-rata uptier exchanges, Chewy guarantee releases, Double-Dip pari-passu claims).
- Compiling Credit Agreement Section 7.02 negative covenants and Section 9.02 pro-rata sharing clauses into Catala default-with-exceptions logic and Z3 / deterministic symbolic proofs (`scripts/catala_z3_lmt_verifier.py`).
- Simulating supply-chain, customer-concentration, or co-lender syndicate contagion via Graph Neural Networks (R-GCN / GAT) or deterministic network diffusion.

## Steps

### 1. Construct Legal Entity & Collateral Graph (FINOS CDM + FIBO)

Represent the corporate structure as a directed attributed graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$:

- Nodes $\mathcal{V}$: Legal entities (HoldCo, Restricted OpCo, Unrestricted Sub, Foreign Non-Guarantor) tagged with localized EBITDA, IP/hard assets, non-cancelable ASC 842 compute leases, and funded debt tranches.
- Edges $\mathcal{E}$: Equity ownership links, upstream/downstream credit guarantees, first/second-lien security pledges, and inter-company loan/royalty agreements.

### 2. Execute Catala Default-Logic & Symbolic LMT Verification (Layer 0 Gate)

Run `scripts/catala_z3_lmt_verifier.py` to evaluate structural priming vectors and enforce Rule #42 and Rule #45:

- **Unrestricted Subsidiary Drop-Down**: Calculate maximum transferable asset value $\Delta \text{EV}_{\text{Leak}}$ permitted under cumulative Builder Basket, general investment baskets, and IP transfer clauses. If `has_jcrew_ip_blocker` is false and $\Delta \text{EV}_{\text{Leak}} > 0$, lock `Layer 0 = 0`.
- **Non-Pro-Rata Uptier Exchange**: Model a $50.1\%$ majority lender coalition amending open-market purchase or pro-rata sharing provisions:
$$\text{Recovery}_{\text{Minority 2nd-Out}} = \frac{\max\left(0, \, \text{EV}_{\text{Distributable}} - \text{Admin} - \text{DIP} - \text{EAD}_{\text{1st-Out Super-Priority}}\right)}{\text{EAD}_{\text{Minority 2nd-Out}}}$$
- **APR Monotonicity Proof**: Verify $\text{Recovery}_{\text{1st-Lien}} \ge \text{Recovery}_{\text{2nd-Lien}} \ge \text{Recovery}_{\text{Unsecured}}$. Any inversion locks `Layer 0 = 0` (`BLOCK_AND_LOG`).

### 3. Propagate Supply-Chain & Syndicate Contagion

Model inter-obligor contagion across trade and financial networks:

- **Revenue/Receivables Shock Propagation**: If counterparty node $u$ defaults, propagate an immediate cash-flow shock $\Delta \text{EBITDA}_v = -w_{uv} \cdot \text{Loss}_u$ to dependent supplier/customer node $v$.
- **Message-Passing Hazard Update**: Update node default hazards iteratively across graph neighborhoods $\mathcal{N}(v)$:
$$h_v^{(l+1)} = \sigma\left( W_0 h_v^{(l)} + \sum_{r \in \mathcal{R}} \sum_{u \in \mathcal{N}_r(v)} \alpha_{uv}^{(r)} W_r h_u^{(l)} \right)$$

### 4. Score Multiplicative Safety & Operator Covenant Intervention

Compute $\text{Final Score} = \text{Layer 0} \times \text{Layer 1}$ and quantify the exact dollar recovery preservation of operator-mandated protections:

- Enforcing J.Crew / Envision IP transfer blockers at the Restricted Subsidiary boundary.
- Requiring $100\%$ affected-lender consent ("sacred rights") for any lien subordination or pro-rata payment waterfall modification.

```bash
python3 scripts/catala_z3_lmt_verifier.py
```

## Gotchas

- Never assume consolidated EBITDA equals collateral-accessible EBITDA: non-guarantor foreign subsidiaries and unrestricted subsidiaries sit outside the credit group security package.
- A $50.1\%$ simple majority required-lender threshold offers zero protection against uptiering unless lien priority and pro-rata sharing are explicitly listed as $100\%$ sacred rights.
