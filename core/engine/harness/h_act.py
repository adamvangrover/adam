"""h_act — post-tool hook: truncate stdout, normalize errors, and enforce tool/skill access."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml
from pydantic import BaseModel, Field

from core.engine.harness.policy import ActionPolicy

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REVOKED_SKILLS_PATH = REPO_ROOT / "config" / "revoked_skills.yaml"


def load_revoked_skills(path: Optional[Path] = None) -> Tuple[Set[str], Set[str]]:
    """Load revoked skill slugs and SHA-256 digests from ``config/revoked_skills.yaml``.

    Fails closed by raising ``ValueError`` if the file exists but cannot be parsed or
    violates the expected mapping/list structure.
    """
    target = path if path is not None else DEFAULT_REVOKED_SKILLS_PATH
    if not target.is_file():
        return set(), set()

    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse revoked skills blocklist {target}: {exc}") from exc

    if raw is None:
        return set(), set()
    if not isinstance(raw, dict):
        raise ValueError(f"Malformed revoked skills blocklist {target}: expected YAML mapping")

    entries = raw.get("revoked_skills", [])
    if entries is None:
        entries = []
    if not isinstance(entries, list):
        raise ValueError(f"Malformed revoked skills blocklist {target}: 'revoked_skills' must be a list")

    slugs: Set[str] = set()
    hashes: Set[str] = set()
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
            raise ValueError(f"Malformed revoked_skills entry in {target}: {entry!r}")
    return slugs, hashes


class ToolResult(BaseModel):
    ok: bool
    stdout: str = ""
    truncated: bool = False
    error: Optional[Dict[str, str]] = None
    data: Any = None


class ToolAccessControl(BaseModel):
    """Per-delegation tool/skill provisioning policy enforced by ``h_act``.

    Follows the Hermes Agent v1.1.0 fail-closed deny-list + per-tool allowlist pattern:
    ``forbidden_tools`` always overrides ``allowed_tools``, and ``revoked_skills`` (local
    or global ``config/revoked_skills.yaml``) always overrides ``allowed_skills``.
    """

    allowed_tools: List[str] = Field(default_factory=list)
    forbidden_tools: List[str] = Field(default_factory=list)
    allowed_skills: List[str] = Field(default_factory=list)
    revoked_skills: List[str] = Field(default_factory=list)
    max_tool_calls: int = Field(default=16, ge=0)

    def is_tool_allowed(self, tool_name: str) -> bool:
        if tool_name in self.forbidden_tools:
            return False
        return tool_name in self.allowed_tools

    def is_skill_allowed(
        self,
        skill_name: str,
        *,
        skill_sha256: Optional[str] = None,
        global_revoked_path: Optional[Path] = None,
    ) -> bool:
        if skill_name in self.revoked_skills:
            return False
        try:
            revoked_slugs, revoked_hashes = load_revoked_skills(global_revoked_path)
        except ValueError:
            # Fail closed on unreadable/corrupt blocklist
            return False
        if skill_name in revoked_slugs:
            return False
        if skill_sha256 and skill_sha256.strip().lower() in revoked_hashes:
            return False
        return skill_name in self.allowed_skills


def enforce_tool_access(tool_name: str, access: ToolAccessControl) -> Optional[ToolResult]:
    """Return a denied ``ToolResult`` if ``tool_name`` is not provisioned, else ``None``."""
    if tool_name in access.forbidden_tools:
        return ToolResult(
            ok=False,
            error={
                "type": "ToolAccessDenied",
                "message": f"Tool '{tool_name}' is explicitly forbidden by delegation provision",
            },
        )
    if tool_name not in access.allowed_tools:
        return ToolResult(
            ok=False,
            error={
                "type": "ToolAccessDenied",
                "message": f"Tool '{tool_name}' is not in delegation allowed_tools",
            },
        )
    return None


def enforce_skill_access(
    skill_name: str,
    access: ToolAccessControl,
    *,
    skill_sha256: Optional[str] = None,
    global_revoked_path: Optional[Path] = None,
) -> Optional[ToolResult]:
    """Return a fail-closed denied ``ToolResult`` if ``skill_name`` is revoked or unprovisioned."""
    if skill_name in access.revoked_skills:
        return ToolResult(
            ok=False,
            error={
                "type": "SkillRevoked",
                "message": f"Skill '{skill_name}' is explicitly revoked in delegation policy",
            },
        )
    try:
        revoked_slugs, revoked_hashes = load_revoked_skills(global_revoked_path)
    except ValueError as exc:
        return ToolResult(
            ok=False,
            error={
                "type": "SkillBlocklistCorrupt",
                "message": str(exc),
            },
        )
    if skill_name in revoked_slugs:
        return ToolResult(
            ok=False,
            error={
                "type": "SkillRevoked",
                "message": f"Skill '{skill_name}' is revoked in config/revoked_skills.yaml",
            },
        )
    if skill_sha256 and skill_sha256.strip().lower() in revoked_hashes:
        return ToolResult(
            ok=False,
            error={
                "type": "SkillRevoked",
                "message": f"Skill '{skill_name}' matches a revoked SHA-256 digest in config/revoked_skills.yaml",
            },
        )
    if skill_name not in access.allowed_skills:
        return ToolResult(
            ok=False,
            error={
                "type": "SkillAccessDenied",
                "message": f"Skill '{skill_name}' is not in delegation allowed_skills",
            },
        )
    return None


def truncate(text: str, policy: ActionPolicy) -> Tuple[str, bool]:
    if len(text) <= policy.max_stdout_chars:
        return text, False
    omitted = len(text) - policy.max_stdout_chars
    return text[:policy.max_stdout_chars] + policy.truncation_marker.format(omitted=omitted), True


def normalize_error(error: Any, policy: ActionPolicy) -> Dict[str, str]:
    """Map an exception, ``{"error": ...}`` dict or string onto ``{"type", "message"}``."""
    if isinstance(error, BaseException):
        kind, message = type(error).__name__, str(error)
    elif isinstance(error, dict):
        kind, message = str(error.get("error_type", "ToolError")), str(error.get("error", error))
    else:
        kind, message = "ToolError", str(error)
    return {"type": kind, "message": truncate(message, policy)[0]}


def post_tool(raw: Any, policy: ActionPolicy) -> ToolResult:
    if isinstance(raw, BaseException) or (isinstance(raw, dict) and raw.get("error")):
        return ToolResult(ok=False, error=normalize_error(raw, policy),
                          data=raw if isinstance(raw, dict) else None)
    if isinstance(raw, str):
        stdout, cut = truncate(raw, policy)
        return ToolResult(ok=True, stdout=stdout, truncated=cut)
    if isinstance(raw, dict) and isinstance(raw.get("stdout"), str):
        stdout, cut = truncate(raw["stdout"], policy)
        return ToolResult(ok=True, stdout=stdout, truncated=cut, data={**raw, "stdout": stdout})
    return ToolResult(ok=True, data=raw)
