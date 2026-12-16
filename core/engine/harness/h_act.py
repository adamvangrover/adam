"""h_act — post-tool hook: truncate stdout and normalize errors into a ``ToolResult``."""
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from core.engine.harness.policy import ActionPolicy


class ToolResult(BaseModel):
    ok: bool
    stdout: str = ""
    truncated: bool = False
    error: Optional[Dict[str, str]] = None
    data: Any = None


class ToolAccessControl(BaseModel):
    """Per-delegation tool/skill provisioning policy enforced by ``h_act``."""

    allowed_tools: List[str] = Field(default_factory=list)
    forbidden_tools: List[str] = Field(default_factory=list)
    allowed_skills: List[str] = Field(default_factory=list)
    max_tool_calls: int = Field(default=16, ge=0)

    def is_tool_allowed(self, tool_name: str) -> bool:
        if tool_name in self.forbidden_tools:
            return False
        return tool_name in self.allowed_tools

    def is_skill_allowed(self, skill_name: str) -> bool:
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
