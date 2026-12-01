# Market Mayhem 2026-11-25 — acceptance kit (Sprint 0, unsealed)

Fixture for `uv run adam slice` and later CI wiring. **Contains no market data.** Every series value is
`PENDING`; nothing here may be published or cited as observed.

| File | Source | Status |
|:-----|:-------|:-------|
| `pdil_v30_next.json` | Capsule §6.1 (`docs/ADAM_V30_NEXT_GENESIS_CAPSULE.md`), extracted verbatim | Canonical PDIL ruleset `pdil_v30.next.2026-11-25` |
| `market_mayhem_2026_11_25.prov.json` | Capsule §4 / §4.1 EvidenceEnvelope v2 header | Header patch: `pdil_ruleset_version`, `governance_gate` (Tier 2, HOLD), PROV-O block; 5 `PENDING` envelopes, all `artifact_sha256: null` (unsealed) |
| `market_mayhem_2026_11_25.csv` | Series named by the §6.1 rules | All values `PENDING` |
| `SHA256SUMS` | `sha256sum pdil_v30_next.json` | Kit-local evaluator integrity manifest (not yet a trusted, signed manifest — capsule §6.3 item 3) |
| CSS fix | — | **TODO:** the repaired CSS patch was not in the repository or the brief; add it here when supplied |

Expected result today: `adam slice` → Layer 0 `HOLD`, exit `2` (unsealed hashes, Tier 2 publication without
a valid human approval). Reaching `PASS` requires observed, sealed evidence and an Ed25519 approval bound to the
artifact digest (capsule §9.2); no CLI flag can grant it.

Regenerate `SHA256SUMS` after an approved PDIL change: `sha256sum pdil_v30_next.json > SHA256SUMS`.
