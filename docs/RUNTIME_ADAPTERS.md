# Portable Runtime Adapters (`v30.next-T0`)

How to use `prompt_library/top50_adam_prompts.yaml` and `evals/model_registry.yaml` outside this repo. Adapted from the
Dec 27, 2026 portable pack. Jules is deprecated in this pack and left out of the roster.

## 1. Repo, CI and local CLI

```bash
python3 scripts/audit_prompt_library.py     # exits 1 on any routing violation
python3 scripts/export_portable_pack.py     # audits first, then writes dist/portable_pack/ (git-ignored)
```

Neither script uses the network.

## 2. Chat, Cowork, Muse and Grokbot

- Paste a block from `chat_prompt_bundle.md`. It already starts with the prompt's Layer 0 header. Fill in the `{variables}`.
- The bundle leaves out ADAM-10 and ADAM-35 (VPC only) and ADAM-30 (deterministic kernel only). Do not run them in chat.
- Bind every `[OBSERVED]` figure to a retrievable `artifact_sha256`. Never promote `[MODEL EST.]` or `[PENDING]` by consensus.
- For blind verification, paste the output into a session on the assigned `verifier` family, without the producer's
  reasoning.

## 3. Devin, Copilot, Antigravity, Hermes and other agents

Read `agent_envelopes.json`:

| Field | Meaning |
|---|---|
| `TOOLS_MCP` | Allowlist of PDIL tools |
| `MODEL_ROUTE`, `VERIFIER_ROUTE` | Model alias, family and registry status |
| `OUTPUT_CONTRACT` | Required evidence tags, PROV-O hash and output schema |
| `STOP_GATES` | Header profile, deterministic, MNPI, persistent and human-approval gates |

A `shadow_only` route needs Tier 2 promotion before production use. Never auto-merge, edit `h_ver` without approval, or
send data outside the VPC when `mnpi_vpc_eligible` is true.
