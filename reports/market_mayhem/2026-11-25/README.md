# Market Mayhem 2026-11-25 — acceptance kit (Sprint 0, unsealed)

Fixture for `uv run adam slice` and later CI wiring. **Contains no market data.** Every series value is
`PENDING`; nothing here may be published or cited as observed.

| File | Source | Status |
|:-----|:-------|:-------|
| `pdil_v30_next.json` | Capsule §6.1 (`docs/ADAM_V30_NEXT_GENESIS_CAPSULE.md`), extracted verbatim, plus the additive `catalyst_state_transition` rule | Canonical PDIL ruleset `pdil_v30.next.2026-11-25` |
| `market_mayhem_2026_11_25.prov.json` | Capsule §4 / §4.1 EvidenceEnvelope v2 header | Header patch: `pdil_ruleset_version`, `governance_gate` (Tier 2, HOLD), PROV-O block; 5 `PENDING` envelopes, all `artifact_sha256: null` (unsealed) |
| `market_mayhem_2026_11_25.csv` | Series named by the §6.1 rules | All values `PENDING` |
| `SHA256SUMS` | `sha256sum pdil_v30_next.json` | Kit-local evaluator integrity manifest (not yet a trusted, signed manifest — capsule §6.3 item 3) |
| `rendered/` (`.html`, `.pdf`, `BUILD_SHA256SUMS`) | `python scripts/build_market_mayhem.py` (Python 3.12 stdlib, templates in `scripts/templates/market_mayhem_kit.*`) | Deterministic render of the current kit (all `PENDING`, Layer 0 `HOLD`); CI `ci-market-mayhem-build.yml` rebuilds and diffs it |
| CSS fix | — | **TODO:** the repaired CSS patch was not in the repository or the brief; add it here when supplied |

Expected result today: `adam slice` → Layer 0 `HOLD`, exit `2` (unsealed hashes, Tier 2 publication without
a valid human approval). Reaching `PASS` requires observed, sealed evidence and an Ed25519 approval bound to the
artifact digest (capsule §9.2); no CLI flag can grant it.

Regenerate `SHA256SUMS` after an approved PDIL change: `sha256sum pdil_v30_next.json > SHA256SUMS`.

### Catalyst state machine (`catalyst_state_transition`)

States: `NORMAL_MONITORING`, `CATALYST_WATCH`, `ELEVATED_STRESS`, `DISTRESSED_FREEZE`. Inputs: `prior_state`,
`hy_oas_bps`, `hy_5d_widening_bps`, `dow_close_pct`, `vix`, `human_release_approved` (boolean). Rules are evaluated
in order; the thresholds are the §6.1 thresholds, kept in the JSON only:

1. Any input missing or null, or an unknown `prior_state` → `INVALID_INPUT`.
2. `hy_oas_bps >= 450` → `DISTRESSED_FREEZE`.
3. `prior_state == DISTRESSED_FREEZE` and `human_release_approved` is not the boolean `true` → stays `DISTRESSED_FREEZE`.
4. `hy_oas_bps >= 375` or `hy_5d_widening_bps >= 50` → `ELEVATED_STRESS`.
5. `hy_5d_widening_bps >= 40` and `dow_close_pct > 0` and `vix >= 25` (the divergence alert) → `CATALYST_WATCH`.
6. Otherwise → `NORMAL_MONITORING`.

Non-numeric values (e.g. `PENDING`) make the kernel raise, so the evaluation fails closed. Boundary tests:
`tests/unit/test_catalyst_state_machine.py`.

### Deterministic build

`python scripts/build_market_mayhem.py` renders this kit to `rendered/market_mayhem_2026_11_25.{html,pdf}` and writes
`rendered/BUILD_SHA256SUMS`; `--check` rebuilds in memory and exits `4` if the committed bytes differ. The toolchain is
pinned to Python 3.12 with the standard library only (any other version → exit `2`). A `*.css` file added to this
directory (the repaired CSS patch) is appended to the base stylesheet, so rerun the build after adding it.
