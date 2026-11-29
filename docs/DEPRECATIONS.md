# Deprecations & Moves Ledger

Append-only log of everything v30.next deprecates, moves or wraps. Nothing listed here was deleted:
legacy material is kept in place or moved with `git mv` so history is preserved. Removal of any deprecated
item needs its own Tier 2 approved PR (Sprint 1+).

| Status | Meaning |
|:-------|:--------|
| `DEPRECATED` | Still present and working; new work must use the replacement. |
| `MOVED` | Relocated with `git mv`; history follows the file. |
| `WRAPPED` | Kept as-is behind a new contract (port / profile / generator). |
| `ARCHIVED` | Read-only reference material; not loaded at runtime. |

## Sprint 0 (branch `release/v30.next`, 2026-11-29)

| # | Item | Status | Replacement / new location | Notes |
|:-:|:-----|:-------|:---------------------------|:------|
| D-001 | v30.1 `LLM_README.md`, `CONSTITUTION.md` text | ARCHIVED | `docs/legacy/boot_docs_v30.1/` | Root files rewritten as the v30.next boot chain; v30.1 constitution articles retained verbatim as Part III. `AGENTS.md`, `AGENT_CATALOG.md`, `docs/AGENTS_KNOWLEDGE_BASE.md` were extended in place (new §0 / header), legacy sections kept. |
