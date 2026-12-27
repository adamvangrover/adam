"""Append-only, hash-chained out-of-sample forecast ledger (``track_record.jsonl``).

Logs typed probability or ensemble forecasts with a resolution date, resolves realized outcomes
without lookahead leakage against ``ObservationStore.as_of(...)``, scores out-of-sample Brier,
BSS, Murphy decomposition, CRPS/CRPSS, ECE/MCE, abstention metrics, and drift/PSI alarms, and
emits a presentation-ready JSON snapshot for ``apps/studio/``.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.provenance.ledger import ProvenanceRecord
from evals.calibration.scorer import score_resolved_pairs
from src.adam.core.observation import MARKET_KINDS
from src.adam.core.observation_store import Axis, ObservationStore, StoreIntegrityError

FORBIDDEN_CONFIDENCE_KEYS = frozenset(
    {"confidence", "self_reported_confidence", "conviction", "confidence_score"}
)


def _utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_dt(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    raw = value[:-1] + "+00:00" if value.endswith("Z") else value
    dt = datetime.fromisoformat(raw)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class ForecastEntry(BaseModel):
    """One timestamped probability or ensemble call logged prior to resolution."""

    model_config = ConfigDict(extra="forbid")

    forecast_id: str = Field(..., min_length=1)
    agent_id: str = Field(..., min_length=1)
    model_family: str = Field(..., min_length=1)
    instrument: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    kind: Literal["binary", "continuous"]
    probability: Optional[float] = None
    ensemble: Optional[list[float]] = None
    abstained: bool = False
    issued_at: datetime
    resolution_date: datetime
    artifact_sha256: str = ""
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _reject_self_reported_confidence(cls, data: Any) -> Any:
        if isinstance(data, dict):
            bad = FORBIDDEN_CONFIDENCE_KEYS & set(data.keys())
            if bad:
                raise ValueError(f"self-reported confidence fields forbidden: {sorted(bad)}")
        return data

    @model_validator(mode="after")
    def _check_payload(self) -> ForecastEntry:
        if self.issued_at.tzinfo is None:
            self.issued_at = self.issued_at.replace(tzinfo=timezone.utc)
        if self.resolution_date.tzinfo is None:
            self.resolution_date = self.resolution_date.replace(tzinfo=timezone.utc)
        if self.resolution_date < self.issued_at:
            raise ValueError("resolution_date must be >= issued_at")
        if self.abstained:
            if self.probability is not None or self.ensemble is not None:
                raise ValueError("abstained forecast must not supply probability or ensemble")
            return self
        if self.kind == "binary":
            if self.probability is None or not math.isfinite(self.probability) or not (0.0 <= self.probability <= 1.0):
                raise ValueError("binary forecast requires finite probability in [0, 1]")
            if self.ensemble is not None:
                raise ValueError("binary forecast must not supply ensemble")
        else:
            if not self.ensemble or not all(math.isfinite(x) for x in self.ensemble):
                raise ValueError("continuous forecast requires non-empty finite ensemble")
            if self.probability is not None:
                raise ValueError("continuous forecast must not supply probability")
        return self

    def to_event(self) -> dict[str, Any]:
        return {
            "record_type": "forecast",
            "forecast_id": self.forecast_id,
            "agent_id": self.agent_id,
            "model_family": self.model_family,
            "instrument": self.instrument,
            "target": self.target,
            "kind": self.kind,
            "probability": self.probability,
            "ensemble": self.ensemble,
            "abstained": self.abstained,
            "issued_at": _utc_iso(self.issued_at),
            "resolution_date": _utc_iso(self.resolution_date),
            "artifact_sha256": self.artifact_sha256,
            "tags": list(self.tags),
        }


class OutcomeEntry(BaseModel):
    """Realized outcome linked to a logged forecast."""

    model_config = ConfigDict(extra="forbid")

    forecast_id: str = Field(..., min_length=1)
    realized_value: float
    resolved_at: datetime
    source_uri: str = ""
    observation_id: str = ""

    @model_validator(mode="after")
    def _check_finite(self) -> OutcomeEntry:
        if not math.isfinite(self.realized_value):
            raise ValueError("realized_value must be finite")
        if self.resolved_at.tzinfo is None:
            self.resolved_at = self.resolved_at.replace(tzinfo=timezone.utc)
        return self

    def to_event(self) -> dict[str, Any]:
        return {
            "record_type": "outcome",
            "forecast_id": self.forecast_id,
            "realized_value": float(self.realized_value),
            "resolved_at": _utc_iso(self.resolved_at),
            "source_uri": self.source_uri,
            "observation_id": self.observation_id,
        }


class TrackRecordLedger:
    """Append-only, hash-chained JSONL store for out-of-sample forecasts and realized outcomes."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self._records: list[dict[str, Any]] = []
        if path is not None and path.exists():
            self._records = self._load_file(path)

    @staticmethod
    def _load_file(path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                if not raw.strip():
                    continue
                obj = json.loads(raw)
                if not isinstance(obj, dict):
                    raise StoreIntegrityError(f"track_record line {line_no}: expected JSON object")
                rows.append(obj)
        return rows

    def _sync_from_disk(self) -> None:
        if self.path is not None and self.path.exists():
            self._records = self._load_file(self.path)

    def _append(self, event: dict[str, Any]) -> dict[str, Any]:
        self._sync_from_disk()
        forecasts, outcomes = self._index()
        rec_type = event.get("record_type")
        fid = event.get("forecast_id")
        if rec_type == "forecast" and fid in forecasts:
            raise ValueError(f"duplicate forecast_id: {fid!r}")
        if rec_type == "outcome" and fid in outcomes:
            raise ValueError(f"forecast already resolved: {fid!r}")
        prev = self._records[-1]["record_hash"] if self._records else None
        rec = ProvenanceRecord(event=event, previous_hash=prev).as_dict()
        self._records.append(rec)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
        return rec

    def verify(self) -> int:
        """Verify hash chain and uniqueness over every record; return count or raise StoreIntegrityError."""
        self._sync_from_disk()
        prev: Optional[str] = None
        seen_forecasts: set[str] = set()
        seen_outcomes: set[str] = set()
        for idx, rec in enumerate(self._records):
            if rec.get("previous_hash") != prev:
                raise StoreIntegrityError(f"record {idx}: broken previous_hash link")
            ev = rec["event"]
            expected = ProvenanceRecord(event=ev, previous_hash=prev).digest()
            if rec.get("record_hash") != expected:
                raise StoreIntegrityError(f"record {idx}: record_hash mismatch")
            rtype, fid = ev.get("record_type"), ev.get("forecast_id")
            if rtype == "forecast":
                if fid in seen_forecasts:
                    raise StoreIntegrityError(f"record {idx}: duplicate forecast_id {fid!r}")
                seen_forecasts.add(fid)
            elif rtype == "outcome":
                if fid in seen_outcomes:
                    raise StoreIntegrityError(f"record {idx}: duplicate outcome for {fid!r}")
                seen_outcomes.add(fid)
            prev = expected
        return len(self._records)

    def _index(self) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        forecasts: dict[str, dict[str, Any]] = {}
        outcomes: dict[str, dict[str, Any]] = {}
        for rec in self._records:
            ev = rec["event"]
            if ev.get("record_type") == "forecast":
                forecasts[ev["forecast_id"]] = ev
            elif ev.get("record_type") == "outcome":
                outcomes[ev["forecast_id"]] = ev
        return forecasts, outcomes

    def forecast_ids(self) -> set[str]:
        self._sync_from_disk()
        return set(self._index()[0])

    def log_forecast(self, entry: ForecastEntry) -> dict[str, Any]:
        self._sync_from_disk()
        forecasts, _ = self._index()
        if entry.forecast_id in forecasts:
            raise ValueError(f"duplicate forecast_id: {entry.forecast_id!r}")
        return self._append(entry.to_event())

    def log_outcome(self, entry: OutcomeEntry) -> dict[str, Any]:
        self._sync_from_disk()
        forecasts, outcomes = self._index()
        fc = forecasts.get(entry.forecast_id)
        if fc is None:
            raise ValueError(f"unknown forecast_id: {entry.forecast_id!r}")
        if entry.forecast_id in outcomes:
            raise ValueError(f"forecast already resolved: {entry.forecast_id!r}")
        if fc["kind"] == "binary" and float(entry.realized_value) not in (0.0, 1.0):
            raise ValueError(f"binary forecast {entry.forecast_id!r} requires outcome 0 or 1")
        return self._append(entry.to_event())

    def resolve_from_observation_store(
        self,
        store: ObservationStore,
        as_of: datetime,
        axis: Axis = "publication",
    ) -> list[dict[str, Any]]:
        """Auto-resolve due open forecasts from a bitemporal ObservationStore without lookahead."""
        cutoff = _parse_dt(as_of)
        forecasts, outcomes = self._index()
        resolved: list[dict[str, Any]] = []
        for fid, fc in forecasts.items():
            if fid in outcomes:
                continue
            res_dt = _parse_dt(fc["resolution_date"])
            if res_dt > cutoff:
                continue
            obs = store.as_of(
                instrument_id=fc["instrument"],
                field=fc["target"],
                valid_at=res_dt,
                known_at=cutoff,
                axis=axis,
                kinds=MARKET_KINDS,
            )
            if obs is None or obs.value is None or obs.times.valid_time < res_dt:
                continue
            val = float(obs.value)
            if fc["kind"] == "binary" and val not in (0.0, 1.0):
                continue
            rec = self.log_outcome(
                OutcomeEntry(
                    forecast_id=fid,
                    realized_value=val,
                    resolved_at=obs.times.publication_time or obs.times.recorded_time,
                    source_uri=obs.source.canonical_uri or "",
                    observation_id=obs.observation_id,
                )
            )
            resolved.append(rec)
        return resolved

    def score(self, as_of: Optional[datetime] = None, top_misses: int = 5) -> dict[str, Any]:
        """Compute overall and per-agent out-of-sample calibration metrics."""
        self.verify()
        cutoff = _parse_dt(as_of) if as_of is not None else None
        forecasts, outcomes = self._index()

        resolved_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        open_count = 0
        for fid, fc in forecasts.items():
            out = outcomes.get(fid)
            if out is None or (cutoff is not None and _parse_dt(out["resolved_at"]) > cutoff):
                open_count += 1
                continue
            resolved_pairs.append((fc, out))

        resolved_pairs.sort(key=lambda pair: pair[0]["resolution_date"])
        overall = score_resolved_pairs(resolved_pairs)

        by_agent: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for pair in resolved_pairs:
            by_agent[pair[0]["agent_id"]].append(pair)

        agents_report = {
            agent_id: {
                "model_family": pairs[0][0]["model_family"],
                **{k: v for k, v in score_resolved_pairs(pairs).items() if k != "misses"},
            }
            for agent_id, pairs in sorted(by_agent.items())
        }

        return {
            "total_forecasts": len(forecasts),
            "resolved_forecasts": len(resolved_pairs),
            "open_forecasts": open_count,
            "overall": {k: v for k, v in overall.items() if k != "misses"},
            "agents": agents_report,
            "worst_misses": overall["misses"][:top_misses],
        }

    def to_studio_artifact(
        self,
        as_of: Optional[datetime] = None,
        top_misses: int = 5,
    ) -> dict[str, Any]:
        """Emit a Studio-compatible ``track_record_telemetry.v1`` JSON payload."""
        report = self.score(as_of=as_of, top_misses=top_misses)
        return {
            "schema_version": "track_record_telemetry.v1",
            "generated_at": _utc_iso(as_of or datetime.now(timezone.utc)),
            "ledger_path": str(self.path) if self.path else "in-memory",
            "chain_verified_records": len(self._records),
            **report,
        }
