"""Canonical Path-A hot-load MCP resources, prompts, and progressive-disclosure tools.

Registered onto ``server/mcp_server.py`` so any MCP client inherits ADAM's unified capability
manifest, confined canonical skills, Top-50 Layer-0-guarded prompt library, and eval registry.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "adam.manifest.json"
EVALS_REGISTRY_PATH = REPO_ROOT / "evals" / "registry.json"
SKILLS_DISCOVERY_DIR = REPO_ROOT / ".agents" / "skills"
REVOKED_SKILLS_PATH = REPO_ROOT / "config" / "revoked_skills.yaml"
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
PROMPT_ID_RE = re.compile(r"^ADAM-\d{2}$")


def _load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {"error": "adam.manifest.json not found; run python3 scripts/build_machine_index.py"}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _load_revoked_skills(revoked_path: Path = REVOKED_SKILLS_PATH) -> tuple[set[str], set[str]]:
    """Load revoked skill slugs and SHA-256 hashes; raise ValueError on malformed YAML."""
    if not revoked_path.is_file():
        return set(), set()
    raw = yaml.safe_load(revoked_path.read_text(encoding="utf-8"))
    if raw is None:
        return set(), set()
    if not isinstance(raw, dict):
        raise ValueError(f"Malformed revoked skills blocklist: {revoked_path}")
    entries = raw.get("revoked_skills", []) or []
    if not isinstance(entries, list):
        raise ValueError(f"Malformed revoked_skills list in {revoked_path}")
    slugs: set[str] = set()
    hashes: set[str] = set()
    for entry in entries:
        if isinstance(entry, str) and entry.strip():
            slugs.add(entry.strip())
        elif isinstance(entry, dict):
            slug = str(entry.get("slug", "")).strip()
            digest = str(entry.get("sha256", "")).strip().lower()
            if slug:
                slugs.add(slug)
            if digest:
                hashes.add(digest)
        else:
            raise ValueError(f"Invalid entry in revoked_skills: {entry!r}")
    return slugs, hashes


def _read_confined_skill(
    slug: str,
    *,
    revoked_path: Path = REVOKED_SKILLS_PATH,
    manifest_path: Path = MANIFEST_PATH,
    skills_dir: Path = SKILLS_DISCOVERY_DIR,
    repo_root: Path = REPO_ROOT,
) -> str:
    if not SLUG_RE.match(slug):
        return f"Error: invalid skill slug '{slug}'."

    try:
        revoked_slugs, revoked_hashes = _load_revoked_skills(revoked_path)
    except Exception as exc:
        return f"Error: Layer 0 fail-closed — unable to parse revoked skills blocklist: {exc}"

    if slug in revoked_slugs:
        return f"Error: Layer 0 revoked skill '{slug}' is blocked by config/revoked_skills.yaml."

    candidate = skills_dir / slug / "SKILL.md"
    if not candidate.is_file():
        return f"Error: skill '{slug}' not found in .agents/skills/."
    resolved = candidate.resolve()
    if not resolved.is_relative_to(repo_root.resolve()):
        return f"Error: skill '{slug}' resolves outside repository root."

    raw_bytes = resolved.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha in revoked_hashes:
        return f"Error: Layer 0 revoked skill digest ({actual_sha[:12]}...) blocked by config/revoked_skills.yaml."

    manifest = _load_manifest(manifest_path)
    if "error" in manifest:
        return f"Error: Layer 0 fail-closed — {manifest['error']}"
    pinned = next(
        (s for s in manifest.get("skills", []) if isinstance(s, dict) and s.get("id") == slug),
        None,
    )
    if pinned is None:
        return f"Error: Layer 0 integrity check failed — skill '{slug}' is not pinned in adam.manifest.json."
    expected_sha = str(pinned.get("sha256", "")).strip().lower()
    if not expected_sha or actual_sha != expected_sha:
        return (
            f"Error: Layer 0 SHA-256 integrity mismatch for skill '{slug}' "
            f"(expected {expected_sha[:12]}..., got {actual_sha[:12]}...)."
        )

    return raw_bytes.decode("utf-8")


def _render_library_prompt(prompt_id: str, variables_json: str = "{}") -> str:
    if not PROMPT_ID_RE.match(prompt_id):
        return f"Error: invalid prompt_id '{prompt_id}' (expected ADAM-01..ADAM-50)."
    try:
        variables = json.loads(variables_json) if variables_json.strip() else {}
        if not isinstance(variables, dict):
            return "Error: variables_json must decode to a JSON object."
    except json.JSONDecodeError as exc:
        return f"Error: invalid variables_json: {exc}"

    from prompt_library.loader import load_library, load_prompt_template

    lib = load_library()
    entry = next((p for p in lib.prompts if p.id == prompt_id), None)
    if entry is None:
        return f"Error: unknown prompt_id '{prompt_id}'."
    missing = [v for v in entry.variables if v not in variables or not str(variables[v]).strip()]
    if missing:
        filled = {**variables, **{v: f"<{v}>" for v in missing}}
        rendered = load_prompt_template(prompt_id, filled)
        note = f"[NOTE: placeholders left unbound: {', '.join(missing)}]\n\n"
    else:
        rendered = load_prompt_template(prompt_id, variables)
        note = ""
    return (
        f"{note}# {rendered['prompt_id']}: {rendered['title']}\n"
        f"Profile: {rendered['profile']} | Primary: {rendered['primary']} | Verifier: {rendered['verifier']}\n"
        f"Skills: {', '.join(rendered['skill_bindings']) or 'none'} | "
        f"PDIL Tools: {', '.join(rendered['pdil_tools']) or 'none'}\n\n"
        f"## System Prompt\n{rendered['system_prompt']}\n\n"
        f"## User Template\n{rendered['user_prompt']}\n"
    )


def register_hotload_bindings(mcp: Any) -> dict[str, list[str]]:
    """Attach canonical hot-load resources, prompts, and discovery tools onto ``mcp``."""

    @mcp.resource("adam://manifest")
    def get_hotload_manifest() -> str:
        """Returns the Path-A unified hot-load capability manifest (adam.manifest.json)."""
        return json.dumps(_load_manifest(), indent=2)

    @mcp.resource("adam://skills")
    def list_canonical_skills() -> str:
        """Returns compact metadata for all canonical skills (progressive disclosure)."""
        manifest = _load_manifest()
        return json.dumps(manifest.get("skills", []), indent=2)

    @mcp.resource("adam://skills/{slug}")
    def get_canonical_skill(slug: str) -> str:
        """Returns the full SKILL.md for a canonical skill under .agents/skills/."""
        return _read_confined_skill(slug)

    @mcp.resource("adam://prompts")
    def list_canonical_prompts() -> str:
        """Returns compact metadata for ADAM-01..ADAM-50 canonical prompts."""
        manifest = _load_manifest()
        return json.dumps(manifest.get("prompts", []), indent=2)

    @mcp.resource("adam://prompts/{prompt_id}")
    def get_canonical_prompt(prompt_id: str) -> str:
        """Returns a rendered ADAM-01..ADAM-50 prompt with its Layer 0 governance header."""
        return _render_library_prompt(prompt_id)

    @mcp.resource("adam://evals/registry")
    def get_evals_registry() -> str:
        """Returns the canonical eval and benchmark registry (evals/registry.json)."""
        if not EVALS_REGISTRY_PATH.is_file():
            return json.dumps({"error": "evals/registry.json not found"}, indent=2)
        return EVALS_REGISTRY_PATH.read_text(encoding="utf-8")

    @mcp.tool()
    def list_canonical_capabilities(kind: str = "all") -> str:
        """Progressive-disclosure capability lookup from adam.manifest.json (skills|prompts|tasks|workflows|evals|benchmarks|all)."""
        manifest = _load_manifest()
        valid = ("skills", "prompts", "tasks", "workflows", "evals", "benchmarks")
        if kind == "all":
            return json.dumps(
                {
                    "release_version": manifest.get("release_version"),
                    "default_scope": manifest.get("default_scope"),
                    "include_lab": manifest.get("include_lab"),
                    "counts": manifest.get("counts", {}),
                    "canonical_paths": manifest.get("canonical_paths", []),
                    "urls": manifest.get("urls", {}),
                },
                indent=2,
            )
        if kind not in valid:
            return json.dumps({"error": f"invalid kind '{kind}'; expected one of {valid} or 'all'"}, indent=2)
        compact = [
            {
                "id": item.get("id"),
                "path": item.get("path"),
                "token_estimate": item.get("token_estimate"),
                "description": item.get("description") or item.get("title") or item.get("command") or "",
            }
            for item in manifest.get(kind, [])
        ]
        return json.dumps({"kind": kind, "count": len(compact), "items": compact}, indent=2)

    @mcp.prompt()
    def adam_prompt(prompt_id: str = "ADAM-01", variables_json: str = "{}") -> str:
        """Render any ADAM-01..ADAM-50 canonical prompt with Layer 0 governance headers."""
        return _render_library_prompt(prompt_id, variables_json)

    @mcp.prompt()
    def adam_skill_loader(skill_slug: str = "credit-risk-briefing") -> str:
        """Load a canonical ADAM skill (SKILL.md) into context with proposal_only authority."""
        return _read_confined_skill(skill_slug)

    @mcp.prompt()
    def adam_credit_underwriting(entity: str, filing_context: str = "Latest SEC 10-K/10-Q") -> str:
        """Launch canonical leveraged-finance credit underwriting workflow (ADAM-01 + PDIL Layer 0)."""
        return _render_library_prompt("ADAM-01", json.dumps({"entity": entity, "filing_context": filing_context}))

    return {
        "resources": [
            "adam://manifest",
            "adam://skills",
            "adam://skills/{slug}",
            "adam://prompts",
            "adam://prompts/{prompt_id}",
            "adam://evals/registry",
        ],
        "tools": ["list_canonical_capabilities"],
        "prompts": ["adam_prompt", "adam_skill_loader", "adam_credit_underwriting"],
    }


def collect_mcp_inventory(mcp: Any) -> dict[str, Any]:
    """Return deterministic JSON inventory of registered tools, resources, and prompts."""
    tools: list[str] = []
    resources: list[str] = []
    prompts: list[str] = []
    if hasattr(mcp, "_tool_manager") and hasattr(mcp._tool_manager, "_tools"):
        tools = sorted(mcp._tool_manager._tools.keys())
    elif hasattr(mcp, "tools") and isinstance(mcp.tools, list):
        tools = sorted(str(t.get("name", "")) for t in mcp.tools if isinstance(t, dict))
    if hasattr(mcp, "_resource_manager"):
        rm = mcp._resource_manager
        resources = sorted(
            set(getattr(rm, "_resources", {}).keys()) | set(getattr(rm, "_templates", {}).keys())
        )
    elif hasattr(mcp, "resources") and isinstance(mcp.resources, list):
        resources = sorted(str(r.get("path", "")) for r in mcp.resources if isinstance(r, dict))
    if hasattr(mcp, "_prompt_manager") and hasattr(mcp._prompt_manager, "_prompts"):
        prompts = sorted(mcp._prompt_manager._prompts.keys())
    elif hasattr(mcp, "prompts") and isinstance(mcp.prompts, list):
        prompts = sorted(str(p.get("name", "")) for p in mcp.prompts if isinstance(p, dict))
    return {
        "server": getattr(mcp, "name", "Project Adam Financial Engine"),
        "entrypoint": "server/mcp_server.py",
        "counts": {"tools": len(tools), "resources": len(resources), "prompts": len(prompts)},
        "tools": tools,
        "resources": resources,
        "prompts": prompts,
    }
