---
name: perimeter-posture-auditor
description: Fail-closed security posture audits across Google Workspace, GitHub (Dependabot, CodeQL, CI), and local snapshots. Use for security sweeps, Workspace audits, or CI/dependency triage.
---
# perimeter-posture-auditor

Run structured, fail-closed security posture audits across three planes: Identity and Workspace, Repository and Supply Chain, and Local Runtime. Separate deterministic state collection from AI synthesis so silent connector drops never produce false-green reports.

## When to Use

- The user asks for a daily or catch-up security sweep of Gmail, Google Drive, or Google Workspace.
- The user pastes or attaches a `posture_snapshot.json` delta for triage.
- The user wants to audit GitHub Dependabot alerts, CodeQL findings, CI workflow failures, or suspicious PR scripts.
- The user asks to verify whether connectors are live or to run a weekly/monthly security hygiene review.

## Steps

### 1. Fail-Closed Connector Verification

Before reporting any plane as clean, verify that live data actually returned.

- If Gmail or Drive tools return empty payloads or errors, mark that plane as **UNVERIFIED (Connector Offline)** rather than clean.
- If reviewing a `posture_snapshot.json`, check the `generated_at` timestamp. Flag a **DEAD-MAN'S-SWITCH BREACH** if the snapshot is older than 24 hours or if any collector status is `error` or `timeout`.
- Never infer "no alerts" from a failed or empty tool call.

### 2. Identity and Workspace Plane (Gmail and Drive)

Inspect only high-signal routing and access indicators:

- **Gmail filters:** List all filters and flag any forwarding rule, auto-delete rule, or unrecognized destination address.
- **Security and OAuth alerts:** Search for recent sign-in alerts, new device notices, OAuth app grants, recovery changes, and forwarding confirmations. Hydrate full plain-text bodies before stating facts or dates.
- **Google Drive activity:** Check recently modified files for unexpected external owners, anomalous sharing changes, or bulk modifications.
- **Known blind spots:** Explicitly note when manual verification of `myaccount.google.com/security` (third-party OAuth grants and active devices) is still required.

### 3. Repository and Supply-Chain Plane

Prioritize active runtime risk over archived noise:

- **Active vs. archived manifests:** Separate Critical/High alerts in active lockfiles (`uv.lock`, `Cargo.lock`, `package-lock.json`, `pnpm-lock.yaml`) from archived or template directories (`archive/`, `examples/`).
- **Install-script and hook inspection:** Flag any dependency PR (Dependabot or automated agent) that modifies `package.json` lifecycle scripts (`prepare`, `postinstall`, `preinstall`) or introduces Python `.pth` startup hooks.
- **Skill & MCP supply-chain integrity (Hermes Layer 0 gate):** Verify `config/revoked_skills.yaml` parses cleanly (`fail_closed: true`) and confirm every loaded `skills/*/SKILL.md` SHA-256 matches its pinned digest in `adam.manifest.json` (enforced by `server/mcp_hotload_bindings.py` and `core/engine/harness/h_act.py`). Flag any unpinned or digest-drifted skill as `ACTION REQUIRED`.
- **CI/CD gate health:** Report failing security, lint, unit, or integration workflows on `main` and confirm whether fail-closed gates are holding properly.

### 4. Synthesize Delta-First Report

Output a concise, scannable report structured as:

1. **Overall Status:** `SECURE`, `PARTIAL / UNVERIFIED`, or `ACTION REQUIRED`.
2. **Plane-by-Plane Delta Table:** Identity/Workspace, Repository/Supply Chain, and Local Runtime (status, deltas since baseline, and required action).
3. **Top 3 Prioritized Actions:** Ordered by exploitability and blast radius (auth/MCP/core runtime first, archived manifests last).

## Gotchas

- **Silent empty responses:** An empty tool response is not proof of a clean inbox. Always distinguish between "0 matches after verified live query" and "connector offline."
- **Snippet truncation:** Never report CVE details, PR numbers, or sign-in timestamps from email snippets alone; hydrate full message bodies first.
- **Archived noise:** Do not let high-severity advisories in `archive/` directories bury critical runtime vulnerabilities in active lockfiles.
- **No internal ID leaks:** Never expose raw Gmail message IDs, thread IDs, or Drive file IDs in user-facing output.
