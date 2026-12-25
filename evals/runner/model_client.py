"""Multi-family model client for the ADAM benchmark: registry contract, cross-family guard, provider routing.

Secrets are read only from the environment variables named in the registry (``*_env``); with no key present
the client answers in deterministic dry-run mode so the pipeline can be smoke-tested offline.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Type, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

T = TypeVar("T", bound=BaseModel)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = "evals/model_registry.yaml"
NO_VERIFIER = "none"
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _resolve_confined_path(path: str | Path, root: Path = REPO_ROOT) -> Path:
    """Resolve ``path`` (relative paths are taken from the repo root) and refuse anything outside ``root``."""
    candidate = Path(path)
    resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"path escapes repository root: {path}")
    return resolved


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    alias: str
    family: str
    tier: str
    api_model_id: str
    api_key_env: Optional[str] = None
    endpoint_env: Optional[str] = None
    effort: Optional[str] = None
    persistent_allowed: bool = False
    max_wall_clock_sec: int = Field(..., gt=0)
    context_window_tokens: int = Field(..., gt=0)
    long_context_threshold_tokens: Optional[int] = Field(None, gt=0)
    usd_per_1m_in: float = Field(..., ge=0.0)
    usd_per_1m_cached_in: float = Field(..., ge=0.0)
    usd_per_1m_out: float = Field(..., ge=0.0)
    batch_discount_pct: float = Field(0.0, ge=0.0, le=100.0)
    license_class: str
    license_name: str
    mnpi_vpc_eligible: bool = False
    verifier_exclude_family: str
    notes: str = ""
    status: Literal["active", "shadow_only", "quarantined"] = "active"
    allow_thinking_off: bool = True
    auto_fallback_enabled: bool = False
    structured_outputs_v2_strict: bool = False
    require_system_safety_wrapper: bool = False
    effort_policy: Optional[Dict[str, Any]] = None
    routing_exclusions: List[Dict[str, str]] = Field(default_factory=list)
    shadow_tags: List[str] = Field(default_factory=list)
    preferred_sandbox_roles: List[str] = Field(default_factory=list)

    @field_validator("api_key_env", "endpoint_env")
    @classmethod
    def _env_reference_only(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not ENV_NAME.match(value):
            raise ValueError("must be an environment variable name, never a raw secret or URL")
        return value

    @model_validator(mode="after")
    def _self_exclusion(self) -> "ProviderConfig":
        if self.verifier_exclude_family != self.family:
            raise ValueError(f"{self.alias}: verifier_exclude_family must equal family ({self.family})")
        if self.auto_fallback_enabled:
            raise ValueError(f"{self.alias}: auto_fallback_enabled is hard-banned (fail-closed policy)")
        return self


class ModelRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    registry_version: str
    providers: List[ProviderConfig] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _unique_aliases(self) -> "ModelRegistry":
        aliases = [p.alias for p in self.providers]
        if len(aliases) != len(set(aliases)) or NO_VERIFIER in aliases:
            raise ValueError("provider aliases must be unique and may not be 'none'")
        return self

    def get(self, alias: str) -> ProviderConfig:
        for provider in self.providers:
            if provider.alias == alias:
                return provider
        raise ValueError(f"unknown model alias: {alias!r}")


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> ModelRegistry:
    return ModelRegistry.model_validate(yaml.safe_load(_resolve_confined_path(path).read_text(encoding="utf-8")))


class ModelResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alias: str
    family: str
    api_model_id: str
    route: Literal["openai_compat", "openai_responses", "anthropic", "google", "dry_run"]
    text: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = Field(0.0, description="list-rate cost of this synchronous request")
    projected_batch_cost_usd: float = Field(0.0, description="same usage at the provider's batch rate")
    usage_source: Literal["provider", "estimated"] = "provider"
    dry_run: bool = False


def estimate_cost_usd(cfg: ProviderConfig, input_tokens: int, cached_input_tokens: int, output_tokens: int,
                      batch_mode: bool = False) -> float:
    fresh = max(input_tokens - cached_input_tokens, 0)
    usd = (fresh * cfg.usd_per_1m_in + cached_input_tokens * cfg.usd_per_1m_cached_in
           + output_tokens * cfg.usd_per_1m_out) / 1_000_000
    return round(usd * (1 - cfg.batch_discount_pct / 100) if batch_mode else usd, 8)


def assert_cross_family_verifier(registry: ModelRegistry, candidate_alias: str, verifier_alias: str,
                                 deterministic_only: bool = False) -> None:
    """Fail closed before any API spend when the verifier shares the candidate's family."""
    candidate = registry.get(candidate_alias)
    if verifier_alias == NO_VERIFIER:
        if not deterministic_only:
            raise ValueError(f"{candidate_alias}: verifier 'none' is only allowed for deterministic-only prompts")
        return
    verifier = registry.get(verifier_alias)
    if verifier.family == candidate.family or verifier.family == candidate.verifier_exclude_family:
        raise ValueError(f"same-family verifier rejected: {candidate_alias} ({candidate.family}) vs "
                         f"{verifier_alias} ({verifier.family})")


class MultiFamilyModelClient:
    """Routes one synchronous request to the provider API for ``alias``.

    Requests are never submitted through provider Batch APIs, so ``cost_usd`` is priced at list rates on the
    provider-reported usage; the batch-rate figure is reported separately as a projection.
    """

    def __init__(self, registry: ModelRegistry, *, dry_run: Optional[bool] = None):
        self.registry = registry
        self.dry_run = dry_run

    def assert_cross_family_verifier(self, candidate_alias: str, verifier_alias: str,
                                     deterministic_only: bool = False) -> None:
        assert_cross_family_verifier(self.registry, candidate_alias, verifier_alias, deterministic_only)

    def credentials_present(self, cfg: ProviderConfig) -> bool:
        if cfg.endpoint_env:
            return bool(os.environ.get(cfg.endpoint_env))
        return bool(cfg.api_key_env and os.environ.get(cfg.api_key_env))

    async def invoke(self, alias: str, messages: List[Dict[str, str]], *, system: str = "",
                     temperature: float = 0.0, max_output_tokens: int = 2048,
                     purpose: Literal["primary", "verifier"] = "primary") -> ModelResponse:
        cfg = self.registry.get(alias)
        start = time.perf_counter()
        if self.dry_run or (self.dry_run is None and not self.credentials_present(cfg)):
            route, text, usage = "dry_run", _dry_run_text(cfg, messages, purpose), _approx_usage(messages, system)
        elif cfg.endpoint_env:  # self-hosted / VPC: Chat Completions, even when family is "openai"
            route, (text, usage) = "openai_compat", await self._call_openai_compat(cfg, messages, system,
                                                                                   temperature, max_output_tokens)
        elif cfg.family == "openai":
            route, (text, usage) = "openai_responses", await self._call_openai_responses(
                cfg, messages, system, temperature, max_output_tokens)
        elif cfg.family == "anthropic":
            route, (text, usage) = "anthropic", await self._call_anthropic(cfg, messages, system, temperature,
                                                                           max_output_tokens)
        elif cfg.family == "google":
            route, (text, usage) = "google", await self._call_gemini(cfg, messages, system, temperature,
                                                                     max_output_tokens)
        else:
            raise ValueError(f"{alias}: family {cfg.family!r} has no hosted route; set endpoint_env")
        estimated = route == "dry_run" or not (usage["input"] or usage["output"])  # no provider token counts
        if estimated:
            usage = {**_approx_usage(messages, system), "output": max(len(text) // 4, 1)}
        return ModelResponse(alias=alias, family=cfg.family, api_model_id=cfg.api_model_id, route=route, text=text,
                             input_tokens=usage["input"], cached_input_tokens=usage["cached"],
                             output_tokens=usage["output"], latency_ms=(time.perf_counter() - start) * 1000,
                             cost_usd=estimate_cost_usd(cfg, usage["input"], usage["cached"], usage["output"]),
                             projected_batch_cost_usd=estimate_cost_usd(cfg, usage["input"], usage["cached"],
                                                                        usage["output"], batch_mode=True),
                             usage_source="estimated" if estimated else "provider",
                             dry_run=route == "dry_run")

    async def _post(self, cfg: ProviderConfig, url: str, headers: Dict[str, str], body: Dict[str, Any]) -> Dict:
        import httpx

        if not (url.startswith("https://") or url.startswith(("http://localhost", "http://127.0.0.1"))):
            raise ValueError(f"{cfg.alias}: refusing non-https endpoint")
        async with httpx.AsyncClient(timeout=cfg.max_wall_clock_sec) as http:
            resp = await http.post(url, headers=headers, json=body)
            resp.raise_for_status()
            return resp.json()

    def _key(self, cfg: ProviderConfig) -> str:
        return os.environ.get(cfg.api_key_env or "", "")

    async def _call_openai_compat(self, cfg, messages, system, temperature, max_output_tokens):
        base = os.environ[cfg.endpoint_env].rstrip("/")
        headers = {"Authorization": f"Bearer {self._key(cfg)}"} if self._key(cfg) else {}
        body = {"model": cfg.api_model_id, "temperature": temperature, "max_tokens": max_output_tokens,
                "messages": ([{"role": "system", "content": system}] if system else []) + list(messages)}
        data = await self._post(cfg, f"{base}/chat/completions", headers, body)
        usage = data.get("usage") or {}
        return data["choices"][0]["message"]["content"] or "", {
            "input": usage.get("prompt_tokens", 0), "output": usage.get("completion_tokens", 0),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)}

    async def _call_openai_responses(self, cfg, messages, system, temperature, max_output_tokens):
        body: Dict[str, Any] = {"model": cfg.api_model_id, "input": list(messages), "instructions": system,
                                "max_output_tokens": max_output_tokens}
        if cfg.effort:  # reasoning models reject sampling params; effort replaces temperature
            body["reasoning"] = {"effort": cfg.effort}
        else:
            body["temperature"] = temperature
        data = await self._post(cfg, OPENAI_RESPONSES_URL, {"Authorization": f"Bearer {self._key(cfg)}"}, body)
        text = "".join(c.get("text", "") for item in data.get("output", []) for c in item.get("content") or []
                       if c.get("type") == "output_text")
        usage = data.get("usage") or {}
        return text, {"input": usage.get("input_tokens", 0), "output": usage.get("output_tokens", 0),
                      "cached": (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)}

    async def _call_anthropic(self, cfg, messages, system, temperature, max_output_tokens):
        validate_anthropic_request(cfg, system=system)
        headers = {"x-api-key": self._key(cfg), "anthropic-version": "2023-06-01"}
        body = {"model": cfg.api_model_id, "system": system, "messages": list(messages),
                "temperature": temperature, "max_tokens": max_output_tokens}
        data = await self._post(cfg, ANTHROPIC_URL, headers, body)
        usage = data.get("usage") or {}
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        cached = usage.get("cache_read_input_tokens", 0)
        return text, {"input": usage.get("input_tokens", 0) + cached, "output": usage.get("output_tokens", 0),
                      "cached": cached}

    async def _call_gemini(self, cfg, messages, system, temperature, max_output_tokens):
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages]
        body = {"contents": contents, "systemInstruction": {"parts": [{"text": system}]},
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_output_tokens}}
        data = await self._post(cfg, GEMINI_URL.format(model=cfg.api_model_id), {"x-goog-api-key": self._key(cfg)},
                                body)
        parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        usage = data.get("usageMetadata") or {}
        return "".join(p.get("text", "") for p in parts), {
            "input": usage.get("promptTokenCount", 0), "output": usage.get("candidatesTokenCount", 0),
            "cached": usage.get("cachedContentTokenCount", 0)}


def validate_anthropic_request(cfg: ProviderConfig, *, thinking: Optional[str] = None, system: str = "") -> None:
    """Fail-closed guard for Claude 5.6 API constraints (no thinking=off, mandatory system safety wrapper)."""
    if thinking == "off" and not cfg.allow_thinking_off:
        raise ValueError(f"{cfg.alias}: thinking=off is forbidden by api_constraints")
    if cfg.require_system_safety_wrapper and not system.strip():
        raise ValueError(f"{cfg.alias}: system safety wrapper is required")


def validate_structured_output_v2(raw_text: str, schema_cls: Type[T]) -> T:
    """Deterministic Pydantic v2 post-validation for Structured Outputs v2 responses."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    return schema_cls.model_validate_json(cleaned)


def _approx_usage(messages: List[Dict[str, str]], system: str) -> Dict[str, int]:
    chars = len(system) + sum(len(m.get("content", "")) for m in messages)
    return {"input": max(chars // 4, 1), "cached": 0, "output": 0}


def _dry_run_text(cfg: ProviderConfig, messages: List[Dict[str, str]], purpose: str) -> str:
    """Deterministic, offline stand-in response (never used for promotion decisions)."""
    seed = int(hashlib.sha256((cfg.alias + json.dumps(messages, sort_keys=True)).encode()).hexdigest()[:8], 16)
    if purpose == "verifier":
        return json.dumps({"raw_layer1_score": round(3.5 + (seed % 16) / 10, 1), "outcome_correct": seed % 5 != 0,
                           "evidence_attribution_rate": 1.0, "stale_scheduled_catalyst_found": False,
                           "epistemic_promotion_found": False, "unresolved_pending_evidence": False,
                           "verifier_notes": "dry-run"})
    return json.dumps({"answer": f"DRY_RUN {cfg.alias}", "claims": {}, "cited_evidence_ids": [],
                       "stated_confidence": round(0.6 + (seed % 40) / 100, 2), "abstained": False,
                       "tool_calls": [], "jsonLogic_version": None})
