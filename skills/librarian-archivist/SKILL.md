---
name: librarian-archivist
description: Institutional asset, model, and project lifecycle archivist. Manages bitemporal catalogs, W3C PROV-O provenance, cryptographic SHA-256 fingerprinting, cross-entity dependency graphs, and archival tiers across credit facilities, investment portfolios, code repos, and project backlogs.
---
# Institutional Librarian & Archivist

Governed knowledge registry, bitemporal asset catalog, and lifecycle management architecture for credit portfolios, quantitative models, code repositories, and project roadmaps.

## Summary

The Institutional Librarian & Archivist acts as the single source of truth for all enterprise assets. It maintains strongly typed registries, cryptographic content fingerprints, cross-domain relational dependency graphs, and multi-tier archival policies to ensure complete auditable reproducibility under BCBS 239 and Federal Reserve SR 11-7 standards.

## When to Use

- Cataloging new loan facilities, obligor credit dossiers, investment theses, or financial models.
- Managing bitemporal versioning (valid real-world time vs. transaction system time).
- Tracking cross-entity dependency graphs (linking macro regimes to affected credit assets, model versions, and backlog tasks).
- Generating cryptographic SHA-256 manifests and W3C PROV-O provenance ledgers.
- Managing tiered asset retirement from hot operational cache to cold regulatory archives.

## Core Asset Domains & Schema

The Librarian catalogs artifacts across five primary institutional domains:

1. Credit & Investment Facilities
- Obligor entity identifiers (Legal Entity Identifier LEI, CUSIP, ISIN, Ticker).
- Contractual facility specs (Tranche, Committed Amount, Drawn Balance, Spread/Floor, Maturity).
- Covenant registry (Financial ratios, negative covenant baskets, unrestricted sub permissions).
- Active monitoring memos, waiver requests, and credit committee minutes.

2. Quantitative Model Artifacts
- Model specifications (Mathematical formulation, calibration date, release tag).
- Code scripts, numerical root-finding engines, and Monte Carlo seeds.
- Parameter change logs and out-of-time validation cohorts (Brier, Hosmer-Lemeshow).

3. Software & Architecture Repositories
- Codebase commits, API schemas, and AST representations.
- Enterprise prompt engineering manifests and model temperature/top-p configs.
- Deterministic verification suites (jsonLogic AST rules, test fixtures).

4. Project & Workflow Backlogs
- Development sprints, technical debt tickets, and milestone trackers.
- Risk committee deliverables, remediation deadlines, and delegated approval queues.

5. Macro Intelligence & Research
- Historical macro pulse telemetry vectors and published newsletters.
- Cross-asset correlation matrices and stress scenario specifications.

## Archival Lifecycle & Lineage Protocols

### 1. Bitemporal Lineage & Immutability
Every indexed asset record must contain:
- `asset_id`: Globally unique deterministic identifier (UUIDv5 or content hash).
- `valid_time_start` & `valid_time_end`: Real-world effective validity horizon.
- `transaction_time`: Exact immutable ingestion timestamp.
- `sha256_checksum`: Cryptographic fingerprint of canonical payload bytes.
- `prov_o_lineage`: Directed graph linking derived artifacts to their upstream source records.

### 2. Relational Dependency Mapping
Maintain an explicit relational graph connecting assets across tiers:
$$\text{Macro Shock } (\text{SOFR} \uparrow) \longrightarrow \text{Affected Obligors } (L_i) \longrightarrow \text{Impacted Models } (M_j) \longrightarrow \text{Pending Backlog Tickets } (T_k)$$
Enables instant impact analysis when macro conditions shift or models are recalibrated.

### 3. Three-Tier Storage Hierarchy
- Hot Tier (Active Operational): In-flight deal spread sheets, active sprint tickets, live macro state. Sub-second read/write, synchronized with L1/L2 cognitive cache.
- Warm Tier (Indexed Knowledge Base): Closed deals under surveillance, historical model runs, completed quarterly filings. Searchable via hybrid BM25 and vector embeddings.
- Cold Tier (Immutable Regulatory Vault): Historical audit logs, W3C PROV-O manifests, signed credit committee approvals. Write-once, read-many (WORM) storage for audit replay.

## Gotchas

- Never overwrite historical asset records in place; always append a new bitemporal version to preserve retrospective audit trails.
- Enforce strict canonicalization before computing SHA-256 checksums (e.g., sort JSON keys, uniform line endings) to avoid false hash mismatches.
- Ensure all retired or archived models maintain sufficient frozen dependencies for clean-room execution.
