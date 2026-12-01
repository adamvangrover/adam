# apps/studio — ADAM Studio (UI, placeholder)

Canonical home for presentation code (owner tag `UI`). Sprint 0 ships a dependency-free placeholder of the
6-Dimension Decision Packet review console (ADR-004).

* `pnpm install` (from the repo root) — regenerates `pnpm-lock.yaml`; never hand-edit it.
* `pnpm studio:build` → `apps/studio/dist/`; `pnpm studio:dev` → <http://127.0.0.1:5173>.

Rules: no business logic, no financial math, no state mutation; UI reads Path A outputs only.
Sprint 1 harvests legacy UI roots (`showcase/`, `frontend/`, `webapp/`, `portal/`, `public/`, `applications/`,
`ui_nexus/`, `terminals/`, `ufos_showcase/`, `market-mayhem/`) into this package per `config/canonical_tree.yaml`.
