#!/usr/bin/env python3
"""Generate llms.txt, machine_index.json, and adam.manifest.json from config/canonical_tree.yaml.

    python3 scripts/build_machine_index.py           # regenerate all three files
    python3 scripts/build_machine_index.py --verify  # exit 0 if clean, 4 on any violation

--verify fails on: unmapped top-level roots, moved roots that still exist, legacy targets outside the
canonical tree, missing canonical paths, boot-doc references to unmapped legacy roots, skill symlink
drift across .agents/.claude/.devin, missing eval registry paths, and stale generated outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config" / "canonical_tree.yaml"
INDEX = REPO / "machine_index.json"
LLMS = REPO / "llms.txt"
MANIFEST = REPO / "adam.manifest.json"
MANIFEST_SCHEMA = REPO / "schemas" / "adam_manifest.schema.json"
EVALS_REGISTRY = REPO / "evals" / "registry.json"
PROMPTS_YAML = REPO / "prompt_library" / "top50_adam_prompts.yaml"
PYPROJECT = REPO / "pyproject.toml"

PAGES_BASE = "https://adamvangrover.github.io/adam/"
RAW_BASE = "https://raw.githubusercontent.com/adamvangrover/adam/main/"
SKILL_DIRS = (".agents/skills", ".claude/skills", ".devin/skills")
EXIT_PASS, EXIT_FAIL = 0, 4
REF_RE = re.compile(
    r"`(?:\./)?(\.?[A-Za-z0-9_][A-Za-z0-9_.\-]*)/[^`\s]*`|\]\((?:\./)?(\.?[A-Za-z0-9_][A-Za-z0-9_.\-]*)/[^)\s]*\)"
)
VERSION_RE = re.compile(r'^version\s*=\s*"([^"]+)"', re.MULTILINE)


def _yaml():
    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML is required: uv run python scripts/build_machine_index.py")
    return yaml


def load_config() -> dict:
    return _yaml().safe_load(CONFIG.read_text(encoding="utf-8"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes()) if path.is_file() else _sha256_bytes(b"")


def _token_est(text: str) -> int:
    return max(1, len(text) // 4)


def _release_version() -> str:
    if PYPROJECT.is_file():
        m = VERSION_RE.search(PYPROJECT.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    return "30.1.0"


def tracked_roots() -> set[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {p.split("/", 1)[0] for p in out.splitlines() if "/" in p and (REPO / p.split("/", 1)[0]).is_dir()}


def mapped_roots(cfg: dict) -> dict[str, str]:
    """Top-level root -> owner tag, for every root that should exist on disk."""
    tags = {path.split("/", 1)[0]: spec["tag"] for path, spec in cfg["canonical"].items() if "/" not in path}
    tags.update(cfg["canonical_roots"])
    tags.update({r: s["tag"] for r, s in cfg["legacy_roots"].items() if s["disposition"] != "moved"})
    return dict(sorted(tags.items(), key=lambda kv: kv[0].lower()))


def build_index(cfg: dict) -> dict:
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    index.setdefault("entry_points", {}).setdefault("machine", {})["hotload_manifest"] = "adam.manifest.json"
    index["boot_chain"] = cfg["boot_chain"]
    index["canonical_tree"] = {
        "version": cfg["version"],
        "source": "config/canonical_tree.yaml",
        "generated_by": "scripts/build_machine_index.py",
        "paths": cfg["canonical"],
        "lockfiles": cfg["lockfiles"],
    }
    index["legacy_root_map"] = dict(sorted(cfg["legacy_roots"].items(), key=lambda kv: kv[0].lower()))
    index["directory_map"]["description"] = (
        "Canonical owner tag for every top-level directory, generated from config/canonical_tree.yaml by "
        "scripts/build_machine_index.py (edit the YAML, not this file). Enforced by "
        "tests/unit/test_architecture_boundaries.py: new top-level directories fail CI until tagged, and PATH_A "
        "code may not import PATH_B or DEPRECATED_ARCHIVE code. Tags follow current dependencies (code wins)."
    )
    index["directory_map"]["directories"] = mapped_roots(cfg)
    return index


def _load_skills_and_prompts() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    yaml = _yaml()
    prompts_raw = yaml.safe_load(PROMPTS_YAML.read_text(encoding="utf-8")) if PROMPTS_YAML.is_file() else {}
    prompt_list = prompts_raw.get("prompts", []) if isinstance(prompts_raw, dict) else []
    skill_to_prompts: dict[str, list[str]] = {}
    prompts: list[dict[str, Any]] = []
    for p in prompt_list:
        if not isinstance(p, dict) or not p.get("id"):
            continue
        pid = str(p["id"])
        for slug in p.get("skill_bindings") or []:
            skill_to_prompts.setdefault(str(slug), []).append(pid)
        rendered = f"{p.get('system_prompt', '')}\n{p.get('user_template', '')}"
        prompts.append({
            "id": pid,
            "title": str(p.get("title", "")),
            "status": "canonical",
            "group": str(p.get("group", "")),
            "tier": str(p.get("tier", "")),
            "profile": str(p.get("profile", "")),
            "hitl_required": bool(p.get("hitl_required", False)),
            "pdil_tools": list(p.get("pdil_tools") or []),
            "skill_bindings": list(p.get("skill_bindings") or []),
            "variables": list(p.get("variables") or []),
            "path": "prompt_library/top50_adam_prompts.yaml",
            "raw_url": f"{RAW_BASE}prompt_library/top50_adam_prompts.yaml",
            "pages_url": f"{PAGES_BASE}api/prompts_index.json",
            "token_estimate": _token_est(rendered),
            "sha256": _sha256_bytes(rendered.encode("utf-8")),
        })

    skills: list[dict[str, Any]] = []
    agents_dir = REPO / ".agents" / "skills"
    if agents_dir.is_dir():
        for link in sorted(agents_dir.iterdir(), key=lambda p: p.name):
            skill_md = link / "SKILL.md"
            if not skill_md.is_file():
                continue
            text = skill_md.read_text(encoding="utf-8")
            meta: dict[str, Any] = {}
            if text.startswith("---\n") and "---\n" in text[4:]:
                parsed = yaml.safe_load(text.split("---\n", 2)[1])
                if isinstance(parsed, dict):
                    meta = parsed
            resolved_dir = link.resolve()
            rel_src = resolved_dir.relative_to(REPO.resolve()).as_posix()
            rel_md = f"{rel_src}/SKILL.md"
            skills.append({
                "id": link.name,
                "name": str(meta.get("name", link.name)),
                "description": str(meta.get("description", "")).strip(),
                "status": "canonical",
                "authority_level": "proposal_only",
                "path": rel_md,
                "raw_url": f"{RAW_BASE}{rel_md}",
                "pages_url": f"{PAGES_BASE}api/skills_index.json",
                "bound_prompts": sorted(skill_to_prompts.get(link.name, [])),
                "token_estimate": _token_est(text),
                "sha256": _sha256_file(skill_md),
            })
    return skills, prompts


def _load_tasks_and_workflows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks: list[dict[str, Any]] = []
    for p in sorted((REPO / "prompt_library" / "tasks").glob("*.md")):
        rel = p.relative_to(REPO).as_posix()
        text = p.read_text(encoding="utf-8")
        tasks.append({
            "id": f"task-{p.stem}",
            "status": "canonical",
            "path": rel,
            "raw_url": f"{RAW_BASE}{rel}",
            "pages_url": None,
            "token_estimate": _token_est(text),
            "sha256": _sha256_file(p),
        })
    cli_path = REPO / "src" / "adam" / "core" / "cli.py"
    if cli_path.is_file():
        cli_sha = _sha256_file(cli_path)
        for tid, cmd, desc in (
            ("cli-slice", "adam slice --json", "Run Layer-0 halt latch -> adapters -> PDIL gate on acceptance kit"),
            ("cli-verify", "adam verify", "Verify protected evaluator assets against config/trusted_manifest.json"),
            ("cli-mcp", "adam mcp --server core", "Start canonical ADAM MCP server (tools, resources, prompts)"),
            ("cli-eval", "adam eval", "Run deterministic accuracy evaluation suite"),
            ("cli-doctor", "adam doctor --json", "Check kill latch, trusted manifest, surfaces, and toolchains"),
        ):
            tasks.append({
                "id": tid,
                "status": "canonical",
                "command": cmd,
                "description": desc,
                "path": "src/adam/core/cli.py",
                "raw_url": f"{RAW_BASE}src/adam/core/cli.py",
                "pages_url": None,
                "token_estimate": _token_est(f"{cmd} {desc}"),
                "sha256": cli_sha,
            })

    workflows: list[dict[str, Any]] = []
    for p in sorted((REPO / "core" / "engine").glob("*_graph.py")):
        rel = p.relative_to(REPO).as_posix()
        text = p.read_text(encoding="utf-8")
        workflows.append({
            "id": p.stem,
            "status": "canonical",
            "kind": "system2_dag",
            "path": rel,
            "raw_url": f"{RAW_BASE}{rel}",
            "pages_url": None,
            "token_estimate": _token_est(text),
            "sha256": _sha256_file(p),
        })
    for wid, rel, kind in (
        ("pdil_acceptance_slice", "src/adam/core/slice.py", "path_a_pipeline"),
        ("pages_deterministic_build", "scripts/build_pages_site.py", "static_publishing"),
    ):
        p = REPO / rel
        if p.is_file():
            text = p.read_text(encoding="utf-8")
            workflows.append({
                "id": wid,
                "status": "canonical",
                "kind": kind,
                "path": rel,
                "raw_url": f"{RAW_BASE}{rel}",
                "pages_url": f"{PAGES_BASE}ag-ui.json" if wid == "pages_deterministic_build" else None,
                "token_estimate": _token_est(text),
                "sha256": _sha256_file(p),
            })
    return tasks, workflows


def _load_evals_and_benchmarks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    evals: list[dict[str, Any]] = []
    benchmarks: list[dict[str, Any]] = []
    if not EVALS_REGISTRY.is_file():
        return evals, benchmarks
    reg = json.loads(EVALS_REGISTRY.read_text(encoding="utf-8"))
    for s in reg.get("suites", []):
        rel = s["dataset_path"]
        p = REPO / rel
        text = p.read_text(encoding="utf-8", errors="ignore") if p.is_file() else ""
        entry = {
            "id": s["id"],
            "status": s.get("status", "canonical"),
            "split": s["split"],
            "format": s["format"],
            "grader": s["grader"],
            "command": s["command"],
            "runner_path": s["runner_path"],
            "record_count": s["record_count"],
            "metrics": s.get("metrics", []),
            "license": s.get("license", reg.get("default_license", "MIT")),
            "export_finetune_ready": bool(s.get("export_finetune_ready", False)),
            "description": s.get("description", ""),
            "path": rel,
            "raw_url": f"{RAW_BASE}{rel}",
            "pages_url": f"{PAGES_BASE}eval_traces.json",
            "token_estimate": _token_est(text),
            "sha256": _sha256_file(p),
        }
        if s.get("kind") == "benchmark":
            benchmarks.append(entry)
        else:
            evals.append(entry)
    return evals, benchmarks


def build_manifest(cfg: dict) -> dict[str, Any]:
    """Build PATH_A-only unified hot-load capability manifest (lab/ and archives excluded by default)."""
    skills, prompts = _load_skills_and_prompts()
    tasks, workflows = _load_tasks_and_workflows()
    evals, benchmarks = _load_evals_and_benchmarks()

    canonical_paths = sorted(
        p for p, spec in cfg["canonical"].items() if spec["tag"] not in ("PATH_B", "DEPRECATED_ARCHIVE")
    )
    excluded_paths = sorted({
        *(f"{p}/" for p, spec in cfg["canonical"].items() if spec["tag"] in ("PATH_B", "DEPRECATED_ARCHIVE")),
        *(f"{r}/" for r, s in cfg["legacy_roots"].items() if s["tag"] in ("PATH_B", "DEPRECATED_ARCHIVE")),
    })
    boot_chain = []
    for step, rel in enumerate(cfg["boot_chain"], 1):
        p = REPO / rel
        text = p.read_text(encoding="utf-8") if p.is_file() else ""
        boot_chain.append({
            "step": step,
            "path": rel,
            "raw_url": f"{RAW_BASE}{rel}",
            "token_estimate": _token_est(text),
            "sha256": _sha256_file(p),
        })

    base = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {}
    preserved = {
        k: base[k]
        for k in ("name", "version", "architecture", "execution_domains", "invariants", "core_paradigms", "surfaces")
        if k in base
    }
    return {
        **preserved,
        "schema_version": "1.0.0",
        "project": "adamvangrover/adam",
        "release_version": _release_version(),
        "canonical_tree_version": cfg["version"],
        "generated_by": "scripts/build_machine_index.py",
        "default_scope": "PATH_A",
        "include_lab": False,
        "urls": {
            "repository": "https://github.com/adamvangrover/adam",
            "pages_base": PAGES_BASE,
            "raw_base": RAW_BASE,
            "llms_txt": f"{PAGES_BASE}llms.txt",
            "llms_full_txt": f"{PAGES_BASE}llms-full.txt",
            "agent_card": f"{PAGES_BASE}.well-known/agent.json",
            "ag_ui": f"{PAGES_BASE}ag-ui.json",
            "manifest_pages": f"{PAGES_BASE}adam.manifest.json",
        },
        "canonical_paths": canonical_paths,
        "excluded_paths": excluded_paths,
        "boot_chain": boot_chain,
        "mcp": {
            "canonical_server": "server/mcp_server.py",
            "cli_command": "adam mcp --server core",
            "tool_registry": "mcp.json",
            "deprecated_servers": ["server/server.py"],
            "supplementary_servers": ["adam-os/mcp/cartridge_tools.py"],
        },
        "counts": {
            "skills": len(skills),
            "prompts": len(prompts),
            "tasks": len(tasks),
            "workflows": len(workflows),
            "evals": len(evals),
            "benchmarks": len(benchmarks),
        },
        "skills": skills,
        "prompts": prompts,
        "tasks": tasks,
        "workflows": workflows,
        "evals": evals,
        "benchmarks": benchmarks,
    }


def render_index(cfg: dict) -> str:
    return json.dumps(build_index(cfg), indent=2, ensure_ascii=False) + "\n"


def render_manifest(cfg: dict) -> str:
    return json.dumps(build_manifest(cfg), indent=2, ensure_ascii=False) + "\n"


def render_llms(cfg: dict) -> str:
    """Render concise (<2k tokens) routing-table llms.txt; legacy harvest map stays in machine_index.json."""
    lines = [
        "# ADAM v30.next",
        "",
        "> Neuro-symbolic multi-agent framework for leveraged finance and credit risk. LLMs hypothesize;",
        "> deterministic JSONLogic/Rust kernels (PDIL) calculate and gate. Safety Over Reward: any Layer 0",
        "> violation is a hard abort. Exit codes: 0 PASS, 2 HOLD, 4 FAIL.",
        "",
        f"Generated by scripts/build_machine_index.py from config/canonical_tree.yaml ({cfg['version']}). Do not hand-edit.",
        "",
        "## Single-Fetch Hot-Load Entrypoints",
        "",
        f"- [Unified Capability Manifest (Path A, 6 primitives)]({PAGES_BASE}adam.manifest.json) | raw: [adam.manifest.json]({RAW_BASE}adam.manifest.json)",
        f"- [A2A Agent Card]({PAGES_BASE}.well-known/agent.json) | [AG-UI Manifest]({PAGES_BASE}ag-ui.json)",
        f"- [Read-Only API Indexes]({PAGES_BASE}api/) ([skills]({PAGES_BASE}api/skills_index.json), [prompts]({PAGES_BASE}api/prompts_index.json), [models]({PAGES_BASE}api/models_index.json))",
        f"- [Full Machine Context]({PAGES_BASE}llms-full.txt) | [Canonical Eval Registry]({RAW_BASE}evals/registry.json)",
        "- Canonical MCP Server: `adam mcp --server core` (`server/mcp_server.py`, tool schemas in [mcp.json](mcp.json))",
        "",
        "## Boot Chain (Read in Order)",
        "",
        *[f"- [{p}]({p}) ([raw]({RAW_BASE}{p})): step {i} of {len(cfg['boot_chain'])}" for i, p in enumerate(cfg["boot_chain"], 1)],
        *[f"- [{p}]({p})" for p in cfg["knowledge"]],
        "",
        "## Canonical Tree (Default Hot-Load Scope: PATH_A; lab/ is Path B opt-in)",
        "",
        *[f"- [{p}/]({p}/) ({s['tag']}): {s['role']}" for p, s in cfg["canonical"].items()],
        "",
        "## Legacy & Boundary Policy",
        "",
        f"- Legacy root harvest map ({len(cfg['legacy_roots'])} roots) lives in [machine_index.json](machine_index.json) and [docs/DEPRECATIONS.md](docs/DEPRECATIONS.md).",
        "- Ignore `lab/` (PATH_B), `archive/`, and `DEPRECATED_ARCHIVE` roots during default inference; see `excluded_paths` in [adam.manifest.json](adam.manifest.json).",
        "",
        "## Optional",
        "",
        *[f"- [{label}]({path})" for path, label in cfg["links"]],
        "",
    ]
    return "\n".join(lines)


def doc_reference_errors(cfg: dict, known: set[str]) -> list[str]:
    files = [*cfg["boot_chain"], *cfg["knowledge"][:2]]
    errors = []
    for name in files:
        path = REPO / name
        if not path.exists():
            errors.append(f"boot doc missing: {name}")
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in REF_RE.finditer(line):
                root = match.group(1) or match.group(2)
                if root not in known and not (REPO / root).is_file():
                    errors.append(f"{name}:{lineno}: unmapped legacy root reference '{root}/'")
    return errors


def skill_parity_errors() -> list[str]:
    errors = []
    dir_sets: dict[str, set[str]] = {}
    for rel in SKILL_DIRS:
        d = REPO / rel
        if not d.is_dir():
            errors.append(f"skill discovery dir missing: {rel}")
            continue
        slugs = set()
        for entry in sorted(d.iterdir(), key=lambda p: p.name):
            if entry.name.startswith("."):
                continue
            resolved = entry.resolve()
            if not resolved.is_relative_to(REPO.resolve()) or not (entry / "SKILL.md").is_file():
                errors.append(f"broken skill link in {rel}/{entry.name}")
                continue
            slugs.add(entry.name)
        dir_sets[rel] = slugs
    if len(dir_sets) == len(SKILL_DIRS):
        baseline = dir_sets[SKILL_DIRS[0]]
        for rel in SKILL_DIRS[1:]:
            if dir_sets[rel] != baseline:
                errors.append(f"skill symlink drift: {rel} != {SKILL_DIRS[0]}")
    return errors


def verify(cfg: dict) -> list[str]:
    errors = []
    legacy = cfg["legacy_roots"]
    mapped = mapped_roots(cfg)
    errors += [f"unmapped top-level root: {r}/ (add it to config/canonical_tree.yaml)" for r in sorted(tracked_roots() - set(mapped))]
    errors += [f"moved root still present: {r}/" for r, s in legacy.items() if s["disposition"] == "moved" and (REPO / r).exists()]
    targets = set(cfg["canonical"]) | {"."}
    errors += [f"legacy root {r}/ targets non-canonical path {s['target']}" for r, s in legacy.items() if s["target"] not in targets]
    errors += [f"canonical path missing: {p}/" for p in cfg["canonical"] if not (REPO / p).is_dir()]
    errors += [f"missing generated or boot file: {p}" for p in [*cfg["boot_chain"], *cfg["generated"]] if not (REPO / p).exists()]
    known = set(mapped) | set(legacy) | set(cfg.get("reference_ignore", []))
    errors += doc_reference_errors(cfg, known)
    errors += skill_parity_errors()
    if EVALS_REGISTRY.is_file():
        reg = json.loads(EVALS_REGISTRY.read_text(encoding="utf-8"))
        for s in reg.get("suites", []):
            for key in ("dataset_path", "runner_path"):
                if not (REPO / s[key]).is_file():
                    errors.append(f"evals/registry.json ({s['id']}): missing {key} '{s[key]}'")
    else:
        errors.append("missing evals/registry.json")
    manifest_obj = build_manifest(cfg)
    if MANIFEST_SCHEMA.is_file():
        try:
            import jsonschema

            jsonschema.validate(instance=manifest_obj, schema=json.loads(MANIFEST_SCHEMA.read_text(encoding="utf-8")))
        except ImportError:
            pass
        except Exception as exc:
            errors.append(f"adam.manifest.json schema violation: {exc}")
    if INDEX.exists() and INDEX.read_text(encoding="utf-8") != render_index(cfg):
        errors.append("machine_index.json is stale: run python3 scripts/build_machine_index.py")
    if LLMS.exists() and LLMS.read_text(encoding="utf-8") != render_llms(cfg):
        errors.append("llms.txt is stale: run python3 scripts/build_machine_index.py")
    if MANIFEST.exists() and MANIFEST.read_text(encoding="utf-8") != json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n":
        errors.append("adam.manifest.json is stale: run python3 scripts/build_machine_index.py")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="check only; exit 4 on any violation")
    args = parser.parse_args()
    cfg = load_config()
    if args.verify:
        errors = verify(cfg)
        for e in errors:
            print(f"FAIL {e}")
        print(f"machine index verify: {'PASS' if not errors else 'FAIL'} "
              f"({len(errors)} violation(s), {len(cfg['legacy_roots'])} legacy roots mapped)")
        return EXIT_FAIL if errors else EXIT_PASS
    INDEX.write_text(render_index(cfg), encoding="utf-8")
    LLMS.write_text(render_llms(cfg), encoding="utf-8")
    MANIFEST.write_text(render_manifest(cfg), encoding="utf-8")
    print(f"wrote {INDEX.name}, {LLMS.name}, {MANIFEST.name}")
    return EXIT_PASS


if __name__ == "__main__":
    sys.exit(main())
