# Trusted Evaluator Manifest

`config/trusted_manifest.json` pins SHA-256 digests of the protected evaluator assets
(`src/adam/core/verify.py` → `PROTECTED_ASSETS`, `PDIL_RULESETS`). Any mismatch sets
`evaluator_integrity_ok = false` → Layer 0 FAIL (exit `4`).

The manifest detects drift; it does not by itself prove approval (a PR can change an asset and regenerate the
manifest together). Approval and signing sit outside the file, so signing never rewrites it:

| Layer | Where | Enforced by |
|---|---|---|
| Owner review | `.github/CODEOWNERS` | GitHub branch protection ("Require review from Code Owners") |
| Manual base check | reviewer | the procedure below |
| Signature and timestamp | GitHub artifact attestation, added when the manifest changes on `main` | `.github/workflows/trusted-manifest-attest.yml` |

The attestation proves which workflow signed which commit, and when. It does not prove who approved the change: that is
the reviewed merge, so branch protection must be on. Each manifest version gets its own attestation and earlier ones
stay. Reverting to an older manifest passes the check, because that version was signed too.

## Checking the signature

The workflow checks `main` every day and fails if the files, manifest and attestation do not agree. To check by hand:

```bash
uv run adam verify
gh attestation verify config/trusted_manifest.json --repo adamvangrover/adam \
  --signer-workflow adamvangrover/adam/.github/workflows/trusted-manifest-attest.yml --source-ref refs/heads/main
```

If signing failed after a merge, re-run the failed workflow run.

## Changing a protected asset

1. Make the change on a branch.
2. Diff every protected path against the base branch and review it:

   ```bash
   git fetch origin
   git diff origin/release/v30.next -- config/trusted_manifest.json core/engine/harness/ \
     schemas/calibration_registry.json src/adam/core/{consensus,slice,verify}.py reports/market_mayhem/
   ```

3. Regenerate the manifest (do not hand-edit it):

   ```bash
   uv run adam verify --write-manifest
   ```

4. Commit the manifest with the change. CI (`rt-gate`) runs `adam verify` and RT-05.
5. Merge after Code Owner review. The workflow then signs the new manifest.
