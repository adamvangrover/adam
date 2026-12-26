"""Dynamic Tier 1-4 + MNPI VPC + persistent_allowed router over evals/model_registry.yaml."""

from __future__ import annotations

from typing import Final, Literal, Optional

from pydantic import BaseModel, ConfigDict

from evals.runner.model_client import ModelRegistry, ProviderConfig, load_registry
from evals.schemas.benchmark_run import BenchmarkFixture
from lab.env_boot_credit_kernel.contracts import EgressMode

TargetTier = Literal[
    "economy_s1",
    "balanced_verifier",
    "frontier_s2",
    "sovereign_open",
    "deterministic_only",
    "T1",
    "T2",
    "T3",
    "T4",
]

_SEMANTIC_TO_TIERS: Final[dict[str, tuple[str, ...]]] = {
    "economy_s1": ("T3", "T2", "T4"),
    "balanced_verifier": ("T2", "T1"),
    "frontier_s2": ("T1",),
    "sovereign_open": ("T4",),
    "T1": ("T1",),
    "T2": ("T2",),
    "T3": ("T3",),
    "T4": ("T4",),
}

_DOMAIN_DEFAULT_TIER: Final[dict[str, TargetTier]] = {
    "deterministic_policy": "deterministic_only",
    "sovereign_mnpi": "sovereign_open",
    "portfolio_surveillance": "balanced_verifier",
    "credit_underwriting": "frontier_s2",
    "engineering_security": "frontier_s2",
    "adversarial_red_team": "frontier_s2",
}


class RoutingPolicyError(ValueError):
    """Raised fail-closed when no model satisfies routing/MNPI/effort invariants."""


class RouteDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fixture_id: str
    target_tier: TargetTier
    deterministic_only: bool
    primary_alias: Optional[str]
    primary_family: Optional[str]
    verifier_alias: Optional[str]
    verifier_family: Optional[str]
    effort: Optional[str]
    mnpi_vpc_enforced: bool


def _is_excluded(provider: ProviderConfig, domain: str, mnpi: bool) -> bool:
    for rule in provider.routing_exclusions:
        if rule.get("domain") == domain:
            return True
        if mnpi and rule.get("classification") == "mnpi_private_credit":
            return True
    return False


class RouterPolicy:
    """Routes BenchmarkFixture tasks against evals/model_registry.yaml."""

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self._registry = registry or load_registry()

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    def infer_target_tier(self, fixture: BenchmarkFixture) -> TargetTier:
        if fixture.mnpi or fixture.domain == "sovereign_mnpi":
            return "sovereign_open"
        return _DOMAIN_DEFAULT_TIER.get(fixture.domain, "frontier_s2")

    def route(
        self,
        fixture: BenchmarkFixture,
        *,
        target_tier: Optional[TargetTier] = None,
        egress_mode: EgressMode = "standard_api",
        requested_effort: Optional[str] = None,
        allow_shadow: bool = False,
        require_verifier: bool = True,
    ) -> RouteDecision:
        tier: TargetTier = target_tier or self.infer_target_tier(fixture)
        mnpi_required = bool(fixture.mnpi or egress_mode == "vpc_zero_egress" or tier == "sovereign_open")

        if tier == "deterministic_only":
            return RouteDecision(
                fixture_id=fixture.fixture_id,
                target_tier=tier,
                deterministic_only=True,
                primary_alias=None,
                primary_family=None,
                verifier_alias=None,
                verifier_family=None,
                effort=None,
                mnpi_vpc_enforced=mnpi_required,
            )

        candidates = self._filter_candidates(
            tier=tier,
            domain=fixture.domain,
            mnpi_required=mnpi_required,
            allow_shadow=allow_shadow,
        )
        if not candidates:
            raise RoutingPolicyError(
                f"No eligible provider for fixture={fixture.fixture_id!r}, tier={tier!r}, mnpi_vpc={mnpi_required}"
            )

        primary = candidates[0]
        effort = self._validate_effort(primary, fixture, requested_effort)

        verifier: Optional[ProviderConfig] = None
        if require_verifier:
            verifier = self.select_cross_family_verifier(
                primary=primary,
                mnpi_required=mnpi_required,
                allow_shadow=allow_shadow,
            )

        return RouteDecision(
            fixture_id=fixture.fixture_id,
            target_tier=tier,
            deterministic_only=False,
            primary_alias=primary.alias,
            primary_family=primary.family,
            verifier_alias=verifier.alias if verifier else None,
            verifier_family=verifier.family if verifier else None,
            effort=effort,
            mnpi_vpc_enforced=mnpi_required,
        )

    def select_cross_family_verifier(
        self,
        *,
        primary: ProviderConfig,
        mnpi_required: bool = False,
        allow_shadow: bool = False,
    ) -> ProviderConfig:
        """Select a verifier where verifier.family != primary.family (prefers T2)."""
        allowed_statuses = {"active", "shadow_only"} if allow_shadow else {"active"}
        pool = [
            p
            for p in self._registry.providers
            if p.status in allowed_statuses
            and p.family.lower() != primary.family.lower()
            and (not mnpi_required or p.mnpi_vpc_eligible)
        ]
        if not pool:
            raise RoutingPolicyError(
                f"No cross-family verifier available for primary={primary.alias!r} "
                f"(family={primary.family!r}, mnpi_vpc={mnpi_required})"
            )
        tier_order = {"T2": 0, "T1": 1, "T4": 2, "T3": 3}
        pool.sort(key=lambda p: (tier_order.get(p.tier, 9), p.usd_per_1m_in + p.usd_per_1m_out, p.alias))
        return pool[0]

    def _filter_candidates(
        self,
        *,
        tier: TargetTier,
        domain: str,
        mnpi_required: bool,
        allow_shadow: bool,
    ) -> list[ProviderConfig]:
        allowed_statuses = {"active", "shadow_only"} if allow_shadow else {"active"}
        preferred_tiers = _SEMANTIC_TO_TIERS.get(tier, ("T1",))
        matches: list[ProviderConfig] = []
        for rank, reg_tier in enumerate(preferred_tiers):
            tier_matches = [
                p
                for p in self._registry.providers
                if p.status in allowed_statuses
                and p.tier == reg_tier
                and (not mnpi_required or p.mnpi_vpc_eligible)
                and not _is_excluded(p, domain, mnpi_required)
            ]
            tier_matches.sort(key=lambda p: (p.usd_per_1m_in + p.usd_per_1m_out, p.alias))
            matches.extend(tier_matches)
            if matches and rank == 0:
                break
        return matches

    def _validate_effort(
        self,
        provider: ProviderConfig,
        fixture: BenchmarkFixture,
        requested_effort: Optional[str],
    ) -> Optional[str]:
        effort = requested_effort if requested_effort is not None else provider.effort
        if effort in ("persistent", "xhigh"):
            if not provider.persistent_allowed:
                raise RoutingPolicyError(
                    f"Effort {effort!r} blocked: provider {provider.alias!r} has persistent_allowed=false"
                )
            if not fixture.persistent_eligible:
                raise RoutingPolicyError(
                    f"Effort {effort!r} blocked: fixture {fixture.fixture_id!r} has persistent_eligible=false"
                )
        return effort
