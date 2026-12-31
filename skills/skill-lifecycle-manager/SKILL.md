---
name: skill-lifecycle-manager
description: Portfolio governance for auditing, A/B testing, upgrading, consolidating, and retiring agent skills. Use when checking skill overlap, trigger collisions, capability gaps, or deprecations.
---
# Skill Lifecycle Manager

A portfolio-level workflow for testing, benchmarking, upgrading, consolidating, deprecating, and retiring user skills so the full skill library stays coherent, non-overlapping, and current.

## When to Use

- Auditing the active skill portfolio for overlapping triggers, duplicated instructions, or conflicting rules.
- Designing and running parallel A/B evaluations between two skill versions (such as v2 vs. v3 or domain-specific vs. general variants).
- Identifying capability gaps, stale references, missing constraints, or upgrade opportunities across related skills.
- Consolidating redundant skills or executing a controlled deprecation and retirement workflow.

## Step 1 - Inventory & Trigger-Collision Audit

Inspect the target user skills (or the full user skill portfolio) and map them into a compact portfolio matrix:

1. **Cluster by domain:** Group related skills (e.g., harness engineering, SRE ops, decision assurance, credit risk, macro intelligence).
2. **Check trigger collisions:** Compare `description` fields for shared keywords or ambiguous phrasing that could cause unintended double-loading or misrouting.
3. **Check rule conflicts:** Flag contradictory defaults across overlapping skills (such as bundled runnable scripts vs. script-free repo execution, conflicting numeric thresholds, or diverging file paths).
4. **Assign lifecycle state:** Tag each skill as `Active`, `Parallel A/B`, `Upgrade Candidate`, `Deprecated`, or `Retire Candidate`.

## Step 2 - Parallel A/B Testing & Evaluation

When comparing two candidate skills (e.g., incumbent vs. successor):

1. **Build a 3-to-5 prompt test suite:** Cover (a) a core happy-path task, (b) an edge-case or guardrail violation test, (c) a cross-skill boundary prompt to check routing precision, and (d) a token-efficiency / conciseness check.
2. **Isolate routing:** Name the target skill explicitly in each test run so results measure instruction quality rather than router noise.
3. **Score deterministically:** Compare candidates on:
   - **Trigger precision:** Fires cleanly on intended prompts without hijacking adjacent skills.
   - **Instruction adherence & safety:** Enforces hard constraints and guardrails without ambiguity.
   - **Coverage fidelity:** Preserves critical numeric thresholds, schemas, and workflows from the incumbent without silent regressions.
   - **Conciseness:** Minimizes prompt bloat and redundant prose.
4. **Recommend a verdict:** Output `Promote Winner`, `Merge Best Elements`, or `Keep Both (Sharpen Triggers)` with specific diffs.

## Step 3 - Gap, Drift & Upgrade Analysis

Review the portfolio for structural weaknesses and maintenance drift:

- **Coverage gaps:** Identify recurring workflows, governance controls, or failure modes not covered by any existing skill.
- **Threshold & reference drift:** Check for outdated version numbers, deprecated paths, or numeric guardrails that exist only in a legacy skill and need migration before retirement.
- **Scope creep:** Flag bloated skills (approaching 500 lines or spanning unrelated domains) that should be split or pruned.
- **Upgrade plan:** Propose targeted, minimal diffs per skill rather than full rewrites.

## Step 4 - Consolidation, Deprecation & Retirement Workflow

Execute lifecycle transitions conservatively with explicit user approval before any mutation:

1. **Preserve before retiring:** Verify that any unique thresholds, formulas, scripts, or gotchas in a retiring skill are migrated to the successor skill or version-controlled repo before deprecation.
2. **Deprecate (optional grace period):** Narrow the legacy skill's `description` to prevent accidental triggering and mark it as deprecated in its summary while parallel validation finishes.
3. **Disable on retirement:** Once the user approves retirement, disable the skill (setting `enabled=false`) so it stops triggering while remaining recoverable.
4. **Permanent deletion:** Because skills cannot be permanently deleted via chat, direct the user to remove disabled retired skills through the **Skills Manager** UI once no longer needed.
5. **Emergency supply-chain revocation:** If a skill is flagged for prompt injection, credential leakage, or upstream compromise, immediately add both its `slug` and `SKILL.md` `sha256` digest to `config/revoked_skills.yaml` (Tier 2 auditable change). Both `core/engine/harness/h_act.py` (`ToolAccessControl`) and `server/mcp_hotload_bindings.py` fail closed on revoked slugs or digests even if the skill is listed in `allowed_skills` or renamed.

## Gotchas

- Never auto-update, merge, or disable a skill without explicit user confirmation of the proposed diff or retirement list.
- Never retire a legacy skill until its unique numeric guardrails, formulas, or bundled scripts are confirmed migrated to the successor skill or repository.
- Keep parallel A/B skills isolated with distinct test prompts; loading two competing versions in the same turn creates conflicting instructions.
- Avoid creating new skills for one-off tasks or narrow tweaks that belong as an update to an existing skill.