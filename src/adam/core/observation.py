"""Observation: one typed, bitemporal value (price, rate, fill, estimate, forecast) and its evidence class.

Every value ADAM handles — executed, quoted, observed, reported, scraped, derived, estimated, synthetic,
forecast or proxy — is one ``Observation``. Its ``epistemic_class`` (ADR-003 / capsule Invariant 5) is computed
from ``kind`` and the evidence present, never taken on trust: a caller may only claim the computed class or a
lower one (``DOWNGRADES``). ``to_envelope()`` emits the EvidenceEnvelope v2 mapping that ``adam slice`` gates.
Pure Pydantic, no I/O.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator


class EpistemicClass(str, Enum):
    OBSERVED = "OBSERVED"
    CALCULATED = "CALCULATED"
    SYNTHETIC_CALIBRATED = "SYNTHETIC_CALIBRATED"
    STATIC_FIXTURE = "STATIC_FIXTURE"
    MODEL_EST = "MODEL_EST"
    PENDING = "PENDING"
    REJECTED = "REJECTED"


class ValueKind(str, Enum):
    EXECUTED = "executed"
    QUOTED = "quoted"
    OBSERVED = "observed"
    REPORTED = "reported"
    SCRAPED = "scraped"
    DERIVED = "derived"
    ESTIMATED = "estimated"
    SYNTHETIC = "synthetic"
    FORECAST = "forecast"
    PROXY = "proxy"


class AdjustmentBasis(str, Enum):
    RAW = "raw"
    SPLIT_ADJUSTED = "split_adjusted"
    TOTAL_RETURN = "total_return"
    NOT_APPLICABLE = "not_applicable"


class PublicationBasis(str, Enum):
    SOURCE = "source"            # release time stated by the publisher (e.g. ALFRED realtime_start)
    UPPER_BOUND = "upper_bound"  # retrieval time: published no later than this; leak-free for backtests
    INFERRED = "inferred"        # estimated (e.g. close + typical lag); not evidence


MARKET_KINDS = {ValueKind.EXECUTED, ValueKind.QUOTED, ValueKind.OBSERVED, ValueKind.REPORTED}
DOWNGRADES = {EpistemicClass.MODEL_EST, EpistemicClass.STATIC_FIXTURE, EpistemicClass.PENDING, EpistemicClass.REJECTED}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

# Read-only mapping of the other label sets in the repo (prompts/system2_deliberation.md,
# schemas/epistemic_grounding_output.json). ``None`` means "keep the computed class": a legacy label never
# promotes a value, it can only keep or lower its computed class.
LEGACY_LABELS: dict[str, Optional[EpistemicClass]] = {
    "VERIFIED": None,
    "SUPERSEDED": None,
    "MODEL EST.": EpistemicClass.MODEL_EST,
    "UNVERIFIED": EpistemicClass.PENDING,
    "PENDING": EpistemicClass.PENDING,
    "CONTESTED": EpistemicClass.PENDING,
    "REJECTED": EpistemicClass.REJECTED,
}


def legacy_label_class(label: str, computed: EpistemicClass) -> EpistemicClass:
    """Class for a legacy epistemic label, given the class computed from evidence (never higher)."""
    key = label.strip().strip("[]").upper()
    if key not in LEGACY_LABELS:
        raise ValueError(f"unknown legacy epistemic label: {label!r}")
    mapped = LEGACY_LABELS[key]
    if mapped is None or computed in (EpistemicClass.PENDING, EpistemicClass.REJECTED):
        return computed
    return mapped


def _utc(value: Optional[datetime]) -> Optional[str]:
    return None if value is None else value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_decimal(value: Decimal) -> str:
    """``100``, ``100.0`` and ``1E+2`` all canonicalize to ``"100"``."""
    text = format(value.normalize(), "f")
    return "0" if text in ("-0", "") else text


class TimeAxes(BaseModel):
    """The timestamps of one value. All must be timezone-aware.

    ``valid_time``/``valid_to``: when the value applies. ``event_time``/``first_tradable_time``: when the
    underlying event happened and when markets could first react. ``publication_time``: when the source
    released it (``publication_basis`` says how we know). ``reported_time``: when an issuer/author claims it.
    ``retrieval_time``: when ADAM fetched or measured it. ``recorded_time``: when ADAM stored this row.
    ``committed_time``/``commit_sha``: when it entered git. ``vintage``: revision label. ``issued_time``/
    ``horizon``: forecast issue time and target. ``model_cutoff``: knowledge cutoff of the generating model.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    valid_time: datetime
    recorded_time: datetime
    valid_to: Optional[datetime] = None
    event_time: Optional[datetime] = None
    first_tradable_time: Optional[datetime] = None
    publication_time: Optional[datetime] = None
    publication_basis: Optional[PublicationBasis] = None
    reported_time: Optional[datetime] = None
    retrieval_time: Optional[datetime] = None
    committed_time: Optional[datetime] = None
    commit_sha: Optional[str] = None
    vintage: Optional[str] = None
    issued_time: Optional[datetime] = None
    horizon: Optional[str] = None
    model_cutoff: Optional[datetime] = None

    @field_validator("*")
    @classmethod
    def _aware(cls, value: Any) -> Any:
        if isinstance(value, datetime) and value.tzinfo is None:
            raise ValueError("timestamps must be timezone-aware")
        return value

    @model_validator(mode="after")
    def _ordered(self) -> TimeAxes:
        if self.valid_to and self.valid_to < self.valid_time:
            raise ValueError("valid_to precedes valid_time")
        if (self.publication_time is None) != (self.publication_basis is None):
            raise ValueError("publication_time and publication_basis go together")
        if self.publication_time and self.retrieval_time and self.publication_time > self.retrieval_time:
            raise ValueError("publication_time is after retrieval_time")
        if self.retrieval_time and self.retrieval_time > self.recorded_time:
            raise ValueError("retrieval_time is after recorded_time")
        return self


class SourceRef(BaseModel):
    """Where a value came from. ``canonical_uri`` is the upstream source; ``storage_uri`` is ADAM's copy and
    never counts as evidence. ``artifact_sha256`` is the hex digest of the artifact the value was read from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str = Field(..., min_length=1)
    publisher: Optional[str] = None
    canonical_uri: Optional[str] = None
    storage_uri: Optional[str] = None
    artifact_sha256: Optional[str] = None
    license: Optional[str] = None
    generator_id: Optional[str] = None
    seed: Optional[int] = None
    calibration_id: Optional[str] = None
    formula: Optional[str] = None
    input_refs: tuple[str, ...] = ()
    internal_ledger_verified: bool = False

    @field_validator("artifact_sha256")
    @classmethod
    def _hex(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _SHA256.match(value):
            raise ValueError("artifact_sha256 must be 64 lowercase hex characters")
        return value


class Observation(BaseModel):
    """One value of ``field`` for ``instrument_id``: a scalar ``value``, forecast ``quantiles`` or a
    ``samples_ref``, or explicitly ``missing``. Immutable: a correction is a new row naming ``supersedes``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    instrument_id: str = Field(..., min_length=1)
    field: str = Field(..., min_length=1)
    kind: ValueKind
    unit: str = Field(..., min_length=1)
    currency: Optional[str] = None
    adjustment_basis: AdjustmentBasis = AdjustmentBasis.NOT_APPLICABLE
    times: TimeAxes
    source: SourceRef
    value: Optional[Decimal] = None
    quantiles: Optional[tuple[tuple[str, Decimal], ...]] = None  # sorted (level, value) pairs
    samples_ref: Optional[str] = None
    missing: bool = False
    claimed_epistemic_class: Optional[EpistemicClass] = None
    supersedes: Optional[str] = None
    contested: bool = False
    flags: tuple[str, ...] = ()

    @field_validator("value")
    @classmethod
    def _finite(cls, value: Optional[Decimal]) -> Optional[Decimal]:
        if value is not None and not value.is_finite():
            raise ValueError("value must be finite; use missing=True for absent values")
        return value

    @field_validator("quantiles", mode="before")
    @classmethod
    def _quantiles(cls, value: Any) -> Any:
        if value is None:
            return None
        try:
            pairs = sorted(((Decimal(str(k)), Decimal(str(v))) for k, v in dict(value).items()), key=lambda kv: kv[0])
        except (ArithmeticError, TypeError, ValueError) as exc:
            raise ValueError("quantile levels and values must be numbers") from exc
        if not pairs:
            raise ValueError("quantiles must not be empty")
        for level, number in pairs:
            if not 0 < level < 1 or not number.is_finite():
                raise ValueError(f"quantile {level} must be in (0, 1) with a finite value")
        levels = [canonical_decimal(k) for k, _ in pairs]
        if len(set(levels)) != len(levels):
            raise ValueError("duplicate quantile levels")
        return tuple(zip(levels, (v for _, v in pairs)))

    @model_validator(mode="after")
    def _consistent(self) -> Observation:
        payloads = sum(x is not None for x in (self.value, self.quantiles, self.samples_ref))
        if self.missing and payloads:
            raise ValueError("a missing observation carries no value")
        if not self.missing and payloads != 1:
            raise ValueError("set exactly one of value, quantiles or samples_ref (or missing=True)")
        if self.kind is ValueKind.FORECAST and (self.times.issued_time is None or not self.times.horizon):
            raise ValueError("forecasts need times.issued_time and times.horizon")
        claimed, computed = self.claimed_epistemic_class, self.computed_epistemic_class()
        if claimed is not None and claimed is not computed and claimed not in DOWNGRADES:
            raise ValueError(f"claimed {claimed.value} exceeds the evidence ({computed.value})")
        return self

    def has_observed_evidence(self) -> bool:
        """ADR-003: https upstream URI, valid/publication/retrieval times, a digest. Inferred times don't count."""
        t, s = self.times, self.source
        return bool(
            s.canonical_uri and s.canonical_uri.startswith("https://") and s.artifact_sha256
            and t.publication_time and t.publication_basis is not PublicationBasis.INFERRED and t.retrieval_time
        )

    def computed_epistemic_class(self) -> EpistemicClass:
        if self.missing:
            return EpistemicClass.PENDING
        if self.kind in MARKET_KINDS:
            return EpistemicClass.OBSERVED if self.has_observed_evidence() else EpistemicClass.PENDING
        if self.kind is ValueKind.DERIVED:
            return EpistemicClass.CALCULATED if self.source.formula and self.source.input_refs else EpistemicClass.PENDING
        # synthetic/estimated/forecast/proxy/scraped: SYNTHETIC_CALIBRATED needs a passed realism gate in the
        # calibration registry (not wired yet), so nothing self-certifies above MODEL_EST here.
        return EpistemicClass.MODEL_EST

    @computed_field  # type: ignore[prop-decorator]
    @property
    def epistemic_class(self) -> EpistemicClass:
        if self.contested and self.claimed_epistemic_class is not EpistemicClass.REJECTED:
            return EpistemicClass.PENDING
        return self.claimed_epistemic_class or self.computed_epistemic_class()

    def canonical_value(self) -> Any:
        if self.missing:
            return {"missing": True}
        if self.value is not None:
            return canonical_decimal(self.value)
        if self.quantiles is not None:
            return {"quantiles": [[k, canonical_decimal(v)] for k, v in self.quantiles]}
        return {"samples_ref": self.samples_ref}

    @computed_field  # type: ignore[prop-decorator]
    @property
    def observation_id(self) -> str:
        """Deterministic: the same value from the same source re-ingested later gets the same id."""
        t = self.times
        key = [self.instrument_id, self.field, _utc(t.valid_time), _utc(t.valid_to), self.kind.value,
               self.source.source_id, t.vintage, _utc(t.issued_time), t.horizon, self.canonical_value(),
               self.unit, self.currency, self.adjustment_basis.value]
        if self.supersedes is not None:  # a correction or retraction is its own row, even with the same value
            key.append(self.supersedes)
        blob = json.dumps(key, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return "obs-" + hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def to_envelope(self, as_of: Optional[date] = None) -> dict[str, Any]:
        """EvidenceEnvelope v2 mapping (ADR-003), the shape ``adam slice`` and ``DataIngestionPort`` carry.
        With ``as_of`` (the report date), ``lag_business_days`` counts weekdays from ``valid_time`` to it."""
        t, s = self.times, self.source
        payload: dict[str, Any] = {"series": self.instrument_id, "field": self.field, "unit": self.unit,
                                   "currency": self.currency, "kind": self.kind.value, "value": None if self.value is None else float(self.value)}
        if self.quantiles is not None:
            payload["quantiles"] = {k: float(v) for k, v in self.quantiles}
        if self.samples_ref is not None:
            payload["samples_ref"] = self.samples_ref
        cls = self.epistemic_class.value
        return {
            "envelope_id": self.observation_id,
            "epistemic_class": cls,
            "claimed_epistemic_class": cls,
            "canonical_uri": s.canonical_uri,
            "storage_uri": s.storage_uri,
            "valid_time": _utc(t.valid_time),
            "publication_time": _utc(t.publication_time),
            "retrieval_time": _utc(t.retrieval_time),
            "lag_business_days": None if as_of is None else business_days_between(t.valid_time.astimezone(timezone.utc).date(), as_of),
            "payload": payload,
            "artifact_sha256": s.artifact_sha256,
            "supersedes": self.supersedes,
        }


def business_days_between(start: date, end: date) -> int:
    """Weekdays after ``start`` up to and including ``end`` (0 when ``end <= start``)."""
    days, day = 0, start
    while day < end:
        day += timedelta(days=1)
        days += day.weekday() < 5
    return days


def epistemic_summary(observations: list[Observation]) -> dict[str, int]:
    summary = {c.value: 0 for c in EpistemicClass}
    for obs in observations:
        summary[obs.epistemic_class.value] += 1
    return summary
