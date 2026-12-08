# apps/studio — ADAM Studio (UI, placeholder)

Canonical home for presentation code (owner tag `UI`). A dependency-free, presentation-only dashboard for the
6-Dimension Decision Packet review console (ADR-004). It renders published JSON artifacts listed in
`src/artifacts/index.json` (the `adam slice --json` report and the acceptance kit's EvidenceEnvelope header) or a
local JSON file picked in the page. It never runs or imports Path A code.

* Publish/refresh artifacts (Python, no Node): `python3 scripts/publish_studio_artifacts.py` (`--check` → exit 1
  when stale; `tests/unit/test_studio_boundary.py` runs it).
* Without pnpm: `node apps/studio/scripts/serve.mjs` → <http://127.0.0.1:5173> (read-only GET/HEAD static server).

* `pnpm install` (from the repo root) — regenerates `pnpm-lock.yaml`; never hand-edit it.
* `pnpm studio:build` → `apps/studio/dist/`; `pnpm studio:dev` → <http://127.0.0.1:5173>.

Rules: no business logic, no financial math, no state mutation; UI reads Path A outputs only.
Sprint 1 harvests legacy UI roots (`showcase/`, `frontend/`, `webapp/`, `portal/`, `public/`, `applications/`,
`ui_nexus/`, `terminals/`, `ufos_showcase/`, `market-mayhem/`) into this package per `config/canonical_tree.yaml`.
