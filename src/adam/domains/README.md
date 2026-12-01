# src/adam/domains/ — PATH A domain packs (placeholder)

Canonical home for pluggable domain packs (`credit`, `macro`, `market_mayhem`, ...). Each pack becomes a uv
workspace member (`src/adam/domains/<pack>/pyproject.toml`, matched by `[tool.uv.workspace] members` in the root
`pyproject.toml`) and talks to the kernel only through `src/adam/core/ports/`.

Sprint 0 ships no code here. Legacy domain code (`core/`, `domains/`, `verticals/`, `financial_digital_twin/`, ...)
is harvested in Sprint 1 per `config/canonical_tree.yaml`; nothing is migrated yet.

Rules: PATH A — never import `lab/`, `research/`, `experimental/`, `tinker_lab/` or `core/experimental/`; material
numbers come from `ComputeKernelPort` (PDIL), never from an LLM.
