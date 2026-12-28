---
name: cache-search-recall
description: Cognitive caching, multi-tiered evidence retrieval, semantic and lexical search routing, and precision context recall. Use when designing or querying context fabrics, bitemporal cache invalidation, hierarchical retrieval-augmented generation (RAG), or vector and relational memory lookups.
---
# Cache, Search & Recall Architecture

Governed multi-tier cognitive memory, hybrid retrieval (BM25 + dense vector embeddings), and bitemporal evidence recall architecture for enterprise agentic systems.

## Summary

The Cache, Search & Recall Architecture establishes an immutable, bitemporal evidence fabric that decouples perception from state and policy. It implements hierarchical caching, hybrid lexical/vector query routing, cryptographic lineage anchoring, and precision context synthesis under token constraints.

## When to Use

- Designing or querying multi-tiered memory systems (L1 In-Memory Hot Cache, L2 Ephemeral Key-Value, L3 Bitemporal Document Store).
- Routing queries between exact lexical matching (tickers, CUSIPs, ISINs, legal clauses) and dense semantic vector search (thematic concepts, narrative risk).
- Implementing bitemporal cache invalidation (valid time vs. transaction time) to prevent retroactive context bleed.
- Synthesizing precision context windows for complex multi-agent debate or quantitative underwriting workflows.
- Verifying cryptographic provenance and citation lineage across enterprise documents.

## Core Steps

### 1. Tiered Cache Topology
Maintain a three-tier memory hierarchy:
- L1 Hot Cache: In-memory runtime state, active obligor parameters, current macro state vector $X_t$. Zero I/O latency, short TTL.
- L2 Ephemeral Index: High-speed key-value / local cache storing intermediate model derivations, sensitivity matrices, and compiled ASTs.
- L3 Evidence Fabric: Immutable, append-only document and filing repository anchored by SHA-256 hashes with bitemporal timestamps.

### 2. Hybrid Search & Intent Routing
Route incoming retrieval requests based on lexical specificity:
- Structured / Lexical Route (BM25 / Exact): Activate for unambiguous alphanumeric tokens (e.g., CUSIP, ISIN, ticker, credit agreement section reference, exact ratio formula).
- Dense Semantic Route (Vector Embeddings): Activate for conceptual, thematic, or narrative queries (e.g., "refinancing pressure", "aggressive EBITDA add-backs", "covenant leakage").
- Hybrid Fusion: Combine dense and sparse results using Reciprocal Rank Fusion (RRF):
$$\text{RRF\_Score}(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_m(d)}, \quad k \approx 60$$

### 3. Bitemporal Lineage & Eviction Protocols
Strictly distinguish two time dimensions:
- Valid Time: The real-world date/time when a financial fact or covenant was legally true.
- Transaction Time: The system timestamp when the record was ingested or recorded into the evidence fabric.
Eviction & Invalidation Rules:
- Evict L1/L2 cache entries when upstream market observations change or new SEC filings are ingested.
- Never mutate L3 historical records; append new bitemporal versions to enable point-in-time audit replay.

### 4. Context Synthesis, Deduplication & Re-Ranking
Synthesize context within agent token limits:
- Deduplicate across near-identical document chunks using cosine similarity clustering.
- Apply Maximum Marginal Relevance (MMR) to maximize information diversity while preserving query relevance.
- Hyperlink primary sources directly to prevent ungrounded hallucinations.

### 5. Provable Auditability & Lineage Tracking
- Compute `inputChecksumSHA256` dynamically over canonical JSON bytes for all cached artifacts.
- Map all recalled facts to the Citation Registry, enforcing the 5-Tier Epistemic Taxonomy (`[VERIFIED]`, `[CALCULATED]`, `[MODEL_EST]`, `[PENDING]`, `[CONTRADICTED -> REMEDIATED]`).

## Gotchas

- Never rely exclusively on vector embeddings for numbers, financial ratios, or contract identifiers; vector cosine similarity frequently confuses numerical values (e.g., "5.0x" vs. "5.5x").
- Never allow transaction time to overwrite valid time; backtesting models must reconstruct historical states exactly as they appeared on the evaluation date.
- Enforce strict token budgeting: over-retrieving dilutes agent focus and increases hallucination risk.
