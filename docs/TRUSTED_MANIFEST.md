# Trusted Evaluator Manifest

`config/trusted_manifest.json` pins SHA-256 digests of the protected evaluator assets
(`src/adam/core/verify.py` → `PROTECTED_ASSETS`, `PDIL_RULESETS`). Any mismatch sets
`evaluator_integrity_ok = false` → Layer 0 FAIL (exit `4`).

The manifest detects drift; it does not by itself prove approval (a PR can change an asset and regenerate the
manifest together). Approval comes from three layers:

| Layer | Where | Enforced by |
|---|---|---|
| Owner review | `.github/CODEOWNERS` | GitHub branch protection ("Require review from Code Owners") |
| Manual base check | reviewer | the procedure below |
| Reviewer sign-off | `approval` block in the manifest | informational; `adam verify` prints it |

## Changing a protected asset

1. Make the change on a branch.
2. Diff every protected path against the base branch and review it:

   ```bash
   git fetch origin
   git diff origin/release/v30.next -- config/trusted_manifest.json core/engine/harness/ \
     schemas/calibration_registry.json src/adam/core/{consensus,slice,verify}.py reports/market_mayhem/
   ```

3. Regenerate the manifest with your sign-off (do not hand-edit the digests):

   ```bash
   uv run adam verify --write-manifest --approved-by "<github-login>" --base-ref "origin/release/v30.next@<sha>"
   ```

   `--write-manifest` without `--approved-by` writes an `UNSIGNED` approval block. A reviewer may fill in
   `approval.approved_by` / `approved_at` / `base_ref` by hand after the manual check; that block is the only
   part of the manifest edited by hand.
4. Commit the manifest with the change. CI (`rt-gate`) runs `adam verify` and RT-05.
