"""Loader for ``prompt_library/top50_adam_prompts.yaml``: confined path, strict variables, Layer 0 header prepend."""
import string
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = "prompt_library/top50_adam_prompts.yaml"
NO_VERIFIER = "none"
DETERMINISTIC_PROFILE = "deterministic_core_policy"


class PromptEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(..., pattern=r"^ADAM-\d{2}$")
    title: str
    group: Optional[str] = None
    tier: Optional[str] = None
    primary: str
    verifier: str
    profile: str
    skill_bindings: List[str] = Field(default_factory=list)
    hitl_required: bool = False
    pdil_tools: List[str] = Field(default_factory=list)
    variables: List[str] = Field(default_factory=list)
    system_prompt: str
    user_template: str

    @model_validator(mode="after")
    def _checks(self) -> "PromptEntry":
        if self.verifier == NO_VERIFIER and self.profile != DETERMINISTIC_PROFILE:
            raise ValueError(f"{self.id}: verifier 'none' is only allowed with profile {DETERMINISTIC_PROFILE}")
        if self.verifier == self.primary:
            raise ValueError(f"{self.id}: verifier must differ from primary")
        used = _placeholders(self.system_prompt) | _placeholders(self.user_template)
        if used != set(self.variables):
            raise ValueError(f"{self.id}: declared variables {sorted(self.variables)} != placeholders {sorted(used)}")
        return self


class PromptLibrary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    library_version: str
    reconstructed_from_spec: bool = False
    afos_version: Optional[str] = None
    jsonlogic_version: Optional[str] = None
    updated_at: Optional[str] = None
    output_contract: Optional[Dict[str, Any]] = None
    layer0_header_profiles: Dict[str, str]
    prompts: List[PromptEntry]

    @model_validator(mode="after")
    def _refs(self) -> "PromptLibrary":
        ids = [p.id for p in self.prompts]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate prompt ids")
        missing = {p.profile for p in self.prompts} - set(self.layer0_header_profiles)
        if missing:
            raise ValueError(f"unknown header profiles: {sorted(missing)}")
        return self


def _placeholders(template: str) -> set:
    return {field for _, field, _, _ in string.Formatter().parse(template) if field}


def _confined(path: str | Path) -> Path:
    candidate = Path(path)
    resolved = (candidate if candidate.is_absolute() else REPO_ROOT / candidate).resolve()
    if not resolved.is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(f"library path escapes repository root: {path}")
    return resolved


def load_library(library_path: str | Path = DEFAULT_LIBRARY) -> PromptLibrary:
    return PromptLibrary.model_validate(yaml.safe_load(_confined(library_path).read_text(encoding="utf-8")))


def load_prompt_template(prompt_id: str, variables: Optional[Dict[str, Any]] = None,
                         library_path: str | Path = DEFAULT_LIBRARY) -> Dict[str, Any]:
    library = load_library(library_path)
    entry = next((p for p in library.prompts if p.id == prompt_id), None)
    if entry is None:
        raise KeyError(f"unknown prompt id: {prompt_id}")
    values = {k: str(v) for k, v in (variables or {}).items()}
    missing = [v for v in entry.variables if v not in values or not values[v].strip()]
    if missing:
        raise ValueError(f"{prompt_id}: missing variables {missing}")
    bound = {k: values[k] for k in entry.variables}
    header = library.layer0_header_profiles[entry.profile].rstrip()
    return {"prompt_id": entry.id, "title": entry.title, "profile": entry.profile,
            "primary": entry.primary, "verifier": entry.verifier,
            "system_prompt": f"{header}\n\n{entry.system_prompt.format_map(bound)}",
            "user_prompt": entry.user_template.format_map(bound),
            "skill_bindings": list(entry.skill_bindings), "hitl_required": entry.hitl_required,
            "pdil_tools": list(entry.pdil_tools), "deterministic_only": entry.verifier == NO_VERIFIER,
            "library_version": library.library_version}
