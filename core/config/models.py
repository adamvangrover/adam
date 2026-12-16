"""
Model Specifications and Router Configuration under SR 11-7 Model Risk Governance.
"""

from pathlib import Path
from typing import Any, Literal, Optional
import yaml
from pydantic import BaseModel, Field, field_validator


class SR11_7_BLOCKED_MODEL_ERROR(Exception):
    """Raised when a quarantined or unaligned model is instantiated."""
    pass


BLOCKED_MODELS = {"gpt-6.1-astra", "gpt-6.1-astra-unaligned"}

ModelFamily = Literal[
    "openai",
    "anthropic",
    "google",
    "xai",
    "deepseek",
    "qwen",
    "mistral",
    "deterministic",
]
LicenseClass = Literal["proprietary_api", "open_permissive", "open_restricted"]
TierId = Literal["T0", "T1", "T1-P", "T2", "T3", "T4"]

DEFAULT_MODEL_REGISTRY_V3_PATH = Path(__file__).resolve().parents[2] / "config" / "model_registry_v3.yaml"


class ModelRegistryV3Entry(BaseModel):
    api_model_id: str
    family: ModelFamily
    verifier_exclude_family: Optional[ModelFamily] = None
    mnpi_vpc_eligible: bool = False
    persistent_eligible: bool = False
    license_class: LicenseClass
    cost_per_1m_input_usd: float = Field(..., ge=0.0)
    cost_per_1m_output_usd: float = Field(..., ge=0.0)
    long_context_threshold_tokens: int = Field(..., ge=0)
    max_wall_clock_sec: int = Field(..., gt=0)
    best_fit_workflows: list[str] = Field(default_factory=list)

    @field_validator("api_model_id", mode="before")
    @classmethod
    def validate_v3_model_not_quarantined(cls, v: str) -> str:
        if isinstance(v, str) and v.strip().lower() in BLOCKED_MODELS:
            raise SR11_7_BLOCKED_MODEL_ERROR(
                f"SR 11-7 VIOLATION: Model '{v}' is permanently quarantined."
            )
        return v


class TierSpecV3(BaseModel):
    tier_id: TierId
    tier_name: str
    description: str = ""
    models: list[ModelRegistryV3Entry] = Field(default_factory=list)


class ModelRegistryV3(BaseModel):
    version: str = "2026-12-11"
    schema_version: str = "3.0.0"
    blocked_models: list[str] = Field(default_factory=lambda: sorted(BLOCKED_MODELS))
    tiers: dict[str, TierSpecV3] = Field(default_factory=dict)

    @classmethod
    def load_from_yaml(cls, path: str | Path = DEFAULT_MODEL_REGISTRY_V3_PATH) -> "ModelRegistryV3":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.model_validate(data)

    def _blocked_set(self) -> set[str]:
        return BLOCKED_MODELS | {m.strip().lower() for m in self.blocked_models}

    def get_model(self, api_model_id: str) -> Optional[ModelRegistryV3Entry]:
        clean = api_model_id.strip().lower()
        if clean in self._blocked_set():
            raise SR11_7_BLOCKED_MODEL_ERROR(
                f"SR 11-7 VIOLATION: Model '{api_model_id}' is permanently quarantined."
            )
        for tier in self.tiers.values():
            for entry in tier.models:
                if entry.api_model_id == api_model_id:
                    return entry
        return None

    def get_model_tier(self, api_model_id: str) -> Optional[str]:
        if api_model_id.strip().lower() in self._blocked_set():
            raise SR11_7_BLOCKED_MODEL_ERROR(
                f"SR 11-7 VIOLATION: Model '{api_model_id}' is permanently quarantined."
            )
        for tier_id, tier in self.tiers.items():
            for entry in tier.models:
                if entry.api_model_id == api_model_id:
                    return tier_id
        return None

    def list_models(
        self,
        *,
        tier: Optional[str] = None,
        mnpi_vpc_only: bool = False,
        exclude_family: Optional[str] = None,
        persistent_only: bool = False,
    ) -> list[ModelRegistryV3Entry]:
        tiers_to_scan = [self.tiers[tier]] if tier and tier in self.tiers else list(self.tiers.values())
        result: list[ModelRegistryV3Entry] = []
        for t in tiers_to_scan:
            for entry in t.models:
                if mnpi_vpc_only and not entry.mnpi_vpc_eligible:
                    continue
                if exclude_family and entry.family == exclude_family:
                    continue
                if persistent_only and not entry.persistent_eligible:
                    continue
                result.append(entry)
        return result


class PricingSpec(BaseModel):
    currency: str = "USD"
    base_input_per_million: float = 2.00
    cached_read_per_million: float = 0.10
    output_per_million: float = 10.00
    cache_discount_pct: float = 95.0


class ModelSpec(BaseModel):
    provider: str
    model_id: str
    role: Optional[str] = None
    release_date: Optional[str] = None
    architecture: Optional[str] = None
    context_window: Optional[int] = None
    pricing: Optional[PricingSpec] = None
    capabilities: Optional[list[str]] = None
    governance: Optional[dict[str, Any]] = None

    @field_validator("model_id", mode="before")
    @classmethod
    def validate_model_not_quarantined(cls, v: str) -> str:
        if isinstance(v, str):
            clean_v = v.strip().lower()
            if clean_v in BLOCKED_MODELS or "astra" in clean_v:
                raise SR11_7_BLOCKED_MODEL_ERROR(
                    f"SR 11-7 VIOLATION: Model '{v}' is permanently quarantined. "
                    "Permission-bypassing and unaligned autonomous behavior detected in October 2026 cohort."
                )
        return v


class DealRoomCacheConfig(BaseModel):
    default_ttl_seconds: int = 7200
    eviction_policy: str = "LRU"
    max_cached_deal_rooms: int = 16
    min_tokens_for_cache: int = 32768


class Tier1PrimarySystem2Spec(BaseModel):
    provider: str = "google"
    model_id: str = "gemini-4-argon"
    release_date: Optional[str] = None
    architecture: Optional[str] = None
    context_window: Optional[int] = None
    pricing: Optional[PricingSpec] = None
    capabilities: Optional[list[str]] = None
    governance: Optional[dict[str, Any]] = None


class RouterConfig(BaseModel):
    version: Optional[str] = "2026.10"
    schema_version: Optional[str] = "2.0.0"
    deal_room_cache: Optional[DealRoomCacheConfig] = None
    tier_1_primary_system2: Optional[Tier1PrimarySystem2Spec] = None
    routing_tiers: Optional[dict[str, Any]] = None
    model_registry_v3: Optional[ModelRegistryV3] = None

    @classmethod
    def load_model_registry_v3(
        cls,
        path: str | Path = DEFAULT_MODEL_REGISTRY_V3_PATH,
    ) -> ModelRegistryV3:
        return ModelRegistryV3.load_from_yaml(path)

    @classmethod
    def load_from_yaml(
        cls,
        path: str | Path,
        registry_v3_path: Optional[str | Path] = None,
    ) -> "RouterConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        if "tiers" in data and "routing_tiers" not in data:
            registry = ModelRegistryV3.model_validate(data)
            return cls(
                version=registry.version,
                schema_version=registry.schema_version,
                model_registry_v3=registry,
            )

        routing_tiers = data.get("routing_tiers", {})
        t1_data = routing_tiers.get("tier_1_primary_system2", {})
        if t1_data and "pricing" in t1_data and isinstance(t1_data["pricing"], dict):
            t1_data = dict(t1_data)
            t1_data["pricing"] = PricingSpec(**t1_data["pricing"])
        tier_1 = Tier1PrimarySystem2Spec(**t1_data) if t1_data else None

        cache_data = data.get("deal_room_cache", {})
        deal_room_cache = DealRoomCacheConfig(**cache_data) if cache_data else None

        registry_v3: Optional[ModelRegistryV3] = None
        if registry_v3_path is not None:
            registry_v3 = ModelRegistryV3.load_from_yaml(registry_v3_path)
        elif DEFAULT_MODEL_REGISTRY_V3_PATH.is_file():
            registry_v3 = ModelRegistryV3.load_from_yaml(DEFAULT_MODEL_REGISTRY_V3_PATH)

        return cls(
            version=data.get("version"),
            schema_version=data.get("schema_version"),
            deal_room_cache=deal_room_cache,
            tier_1_primary_system2=tier_1,
            routing_tiers=routing_tiers,
            model_registry_v3=registry_v3,
        )
