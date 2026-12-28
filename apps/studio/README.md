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

## Message board

`src/board.js` renders `data/message_board/board.jsonl` (posts) and `decisions.jsonl` (operator decisions). The page
drafts posts and decisions; `scripts/message_board.py` validates and records them, then refreshes the artifact.
Both files are hash chains, so if two branches append, re-post the later branch's entries instead of merging the lines.
Promotion rules are in `config/message_board.yaml`; a promotion is a recorded sign-off, and the change ships by PR.
