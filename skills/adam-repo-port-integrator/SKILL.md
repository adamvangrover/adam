---
name: adam-repo-port-integrator
description: Minimal-additive repository scanning, AST security gating, and orthogonal port integration engine (ADAM-PORT-CORE) for adamvangrover/adam. Use when scanning external GitHub repositories or cookbooks (NVIDIA, Meta, Anthropic, OpenAI, Google, Amazon), integrating TypeSafe Jev (jev-rs) System 1 triage, constrained SLM grammar decoding (llguidance, outlines), Rust PyO3 PDIL gatekeepers (canonicaljson-rs, cedar-policy, datalogic-rs, regorus), legal/financial DSLs (Catala, OpenFisca, Z3, FINOS CDM), or Control Barrier Function (CBF) safety shields under multiplicative safety gating (Layer 0 x Layer 1).
---
# ADAM Repo Scan & Minimal-Additive Port Integrator

A deterministic repository scanning and surgical port integration framework for `adamvangrover/adam` that extracts minimal-footprint, high-leverage capabilities while enforcing lexicographic safety invariance (`Final Score = Layer 0 * Layer 1`).

## Summary

This skill governs how external open-source libraries, frontier lab cookbooks, small language model (SLM) grammar maskers, and legal/financial domain-specific languages (DSLs) are scanned, stripped to their minimum orthogonal slice (`<= 1,500` LOC), verified against Sentinel P0 security rules, and wired into the `adamvangrover/adam` pipeline without functional overlap or reward-over-safety trade-offs.

## When to Use

- Scanning external repositories, crates, or frontier lab cookbooks (NVIDIA, Meta, Anthropic, OpenAI, Google, Amazon) for additive capabilities to fork or port into `adamvangrover/adam`.
- Running static AST pre-flight gates (`scripts/repo_scan_gate.py`) to block `pickle`, `eval`, `exec`, unwhitelisted `importlib.import_module`, `xml.etree.ElementTree`, or Path A UI leaks (`streamlit`, `react`, `dash`, `gradio`).
- Wiring TypeSafe Jev (`jev-rs`) System 1 judgments (`choice`/`score >= 0.85`), constrained SLM grammar decoding (`llguidance`, `outlines`), and character-offset provenance (`langextract`, `edgartools`, `lexnlp`).
- Building or auditing GIL-free Rust/PyO3 PDIL gatekeepers (`references/pdil_gate_rust.md`) combining RFC 8785 Canonical JSON (`canonicaljson-rs`, `jcs-admit`), Cedar deny-first MCP policies (`cedar-policy`), `datalogic-rs` JSONLogic, and `regorus` Rego rules.
- Compiling Credit Agreement negative covenants and cash-flow waterfalls using Catala default logic, Z3 SMT proofs, OpenFisca vectorized NumPy arrays, and Control Barrier Function (CBF) toxicity shields (`scripts/neuro_symbolic_ports.py`).

## Steps

### 1. Execute Stage 0 AST Compression & Sentinel P0 Gate

Run `scripts/repo_scan_gate.py` on any candidate module before staging:

- Extract only public class/function AST signatures (Repomix / GitIngest pattern) and compute a canonical SHA-256 digest.
- Enforce Sentinel P0 zero-trust rules: block `pickle.load`/`loads`, `eval`, `exec`, `importlib.import_module`, `xml.etree.ElementTree`, and Path A UI imports.
- Require `loc_count <= 1500` and permissive licensing (MIT, Apache-2.0, BSD). If any check fails, set `Layer 0 = 0` and route to `BLOCK_AND_LOG`.

### 2. Wire Stage 1 System 1 Triage, Constrained SLMs & Offset Grounding

Use `JevSystem1Judgment` and `GroundedSpan` in `scripts/neuro_symbolic_ports.py`:

- Gate incoming filing and market streams through TypeSafe Jev (`jev-rs`) `choice`/`score` triage with a hard `0.85` conviction floor.
- Mask local SLM token generation (`llama.cpp`) to strict schemas via `llguidance` / `outlines-core`.
- Bind every extracted XBRL table (`edgartools`) and legal clause (`lexnlp`) to exact character offsets (`char_start`, `char_end`) and epistemic tiers (`VERIFIED`, `CALCULATED`, `MODEL_EST`, `HYPOTHETICAL`, `THIN`, `REJECTED`).

### 3. Enforce Stage 2 GIL-Free Rust PDIL Gatekeeper

Use the PyO3 pattern in `references/pdil_gate_rust.md` for `/core_kernel` and `src/pdil/gatekeeper.rs`:

- Release the Python GIL via `py.allow_threads(|| ...)` on all validation, hashing, and rule evaluation paths.
- Canonicalize payloads via RFC 8785 (`canonical_json` / `jcs-admit`) and compute the W3C PROV-O `SHA-256` digest prior to state mutation.
- Enforce Cedar `forbid > permit` MCP tool authorization, `datalogic-rs` JSONLogic rules, and `regorus` Rego policies inside stateless metadata handoffs (`metadata={"next_step": ...}`).

### 4. Execute Stage 3 Legal/Financial DSLs & Stage 4 CBF Shield

Run the deterministic solvers in `scripts/neuro_symbolic_ports.py` and verify with `tests/test_neuro_symbolic_ports.py`:

- **Vectorized Waterfall (`compute_vectorized_cads_waterfall`)**: Enforce Rule #41 (20% synergy add-back cap), ASC 842 non-cancelable compute lease inclusion in EBITDAR, and IRC Section 163(j) 30% interest deduction caps across NumPy arrays without `df.iterrows()`.
- **Catala + Z3 Covenant & LMT Verifier (`verify_covenant_and_lmt_safety`)**: Enforce Rule #42 (`DSCR >= 1.05x` floor, J.Crew unrestricted subsidiary IP drop-down blockers, and Serta non-pro-rata uptier blockers).
- **Control Barrier Function Shield (`cbf_safety_filter_order_size`)**: Enforce Rule #43 ($h(x) = 0.82 - \text{VPIN} \ge 0$), clamping order size to `0.0` immediately when toxicity breaches `0.82`.

```bash
PYTHONPATH=scripts python3 -m unittest discover -s tests -p "test_*.py" -v
```

## Gotchas

- Never import full external agent frameworks into Path A (`core/`, `src/`, `afos_v3/`); stage candidate ports in Path B (`experimental/`) first and promote only verified minimal slices after Tier 1 user approval.
- Never allow a high Layer 1 quality or expected alpha score to offset a Layer 0 safety, DSCR, LMT, or VPIN breach (`Final Score = Layer 0 * Layer 1`).
