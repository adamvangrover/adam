# lab/calibration — Layer 3 replay harness (Path B, ADR-004)

`replay.py` replays a frozen case set of historical forecasts with realized outcomes and derives
out-of-sample calibration skill per agent: Brier skill vs. the in-sample base rate for binary cases, ensemble CRPS
skill vs. the in-sample climatological ensemble (per `target`) for continuous cases. Cases dated on/before
`split_as_of` (and resolved by it: `resolved_as_of`, default `as_of`) only build the reference. Skill is per rule and
continuous target (units never mix); weight = case-weighted mean skill clipped to `[0, max_weight]`. Duplicate
case ids or per-case agent forecasts FAIL; the registry write is atomic.
Self-reported confidence is never an input; confidence fields are ignored and recorded as faults.

```bash
uv run python -m lab.calibration.replay --cases lab/calibration/cases/demo_replay_2025.json          # report only
uv run python -m lab.calibration.replay --cases <frozen OBSERVED case set> --write                 # update registry
```

* A case set is frozen when its sibling `SHA256SUMS` pins the file digest; otherwise exit `4`.
* `--write` replaces `agents` + `replay_provenance` in `schemas/calibration_registry.json` only when the case set's
  `epistemic_class` is in the registry `replay.allowed_epistemic_classes` (`OBSERVED`, with an `https://`
  `canonical_uri`); otherwise exit `2` and nothing is written. `cases/demo_replay_2025.json` is a `STATIC_FIXTURE`.
* The registry is a protected asset: after Tier 2 sign-off run `uv run adam verify --write-manifest` and commit
  `config/trusted_manifest.json`. The harness never touches the manifest.
