"""Convert the committed daily snapshots into ``Observation`` rows (read-only; nothing is rewritten).

* ``data/observed/*.json`` (``scripts/publications/build_observed_path.py``): public FRED/Yahoo closes.
  ``publication_time`` is the fetch time (an upper bound: the close was public by then), so rows are leak-free
  for backtests. The snapshot only counts carried-forward fills, so rows after a series' last provider
  observation, and the first row and repeated values of a series that has fills, are kept but marked
  ``PENDING`` (the first row may be a pre-window close).
* ``data/scenarios/*.json`` (``scripts/publications/build_scenario_path.py``): seeded synthetic paths,
  ``kind=synthetic`` and at most ``MODEL_EST``.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

from src.adam.core.observation import (
    AdjustmentBasis,
    EpistemicClass,
    Observation,
    PublicationBasis,
    SourceRef,
    TimeAxes,
    ValueKind,
)


def _read(path: Path) -> tuple[dict[str, Any], str, datetime]:
    raw = path.read_bytes()
    snapshot = json.loads(raw)
    if not isinstance(snapshot, dict) or not {"dates", "series"} <= snapshot.keys():
        raise ValueError(f"{path}: not a dates/series snapshot")
    trace = (snapshot.get("provenance_trace") or [{}])[0]
    generated = datetime.fromisoformat(trace["timestamp"].replace("Z", "+00:00"))
    return snapshot, hashlib.sha256(raw).hexdigest(), generated


def _day(date: str) -> datetime:
    return datetime.fromisoformat(date).replace(tzinfo=timezone.utc)


def _value(number: Any) -> dict[str, Any]:
    return {"missing": True} if number is None else {"value": Decimal(str(number))}


def from_observed_snapshot(path: str | Path, recorded_time: Optional[datetime] = None) -> list[Observation]:
    path = Path(path)
    snapshot, digest, fetched = _read(path)
    if snapshot.get("_estimated") is not False:
        raise ValueError(f"{path}: not an observed snapshot (_estimated must be false)")
    recorded = recorded_time or fetched
    rows: list[Observation] = []
    for key, series in snapshot["series"].items():
        src = series["source"]
        source = SourceRef(source_id=f"{src['provider']}:{src['id']}", publisher=src["provider"],
                           canonical_uri=src["url"], storage_uri=path.as_posix(), artifact_sha256=digest)
        last_observation, has_fills, previous = series.get("last_observation"), series.get("filled", 0) > 0, None
        for date, number in zip(snapshot["dates"], series["values"]):
            flags: tuple[str, ...] = ()
            if last_observation and date > last_observation:
                flags = ("carried_forward",)
            elif has_fills and number is not None and (previous is None or number == previous):
                flags = ("possible_carry_forward",)
            previous = number
            rows.append(Observation(
                instrument_id=source.source_id, field="close", kind=ValueKind.OBSERVED, unit=series["unit"] or "index",
                adjustment_basis=AdjustmentBasis.RAW, source=source, flags=(f"series:{key}", *flags),
                claimed_epistemic_class=EpistemicClass.PENDING if flags else None,
                times=TimeAxes(valid_time=_day(date), publication_time=fetched,
                               publication_basis=PublicationBasis.UPPER_BOUND, retrieval_time=fetched,
                               recorded_time=max(recorded, fetched)),
                **_value(number),
            ))
    return rows


def from_scenario_path(path: str | Path, recorded_time: Optional[datetime] = None) -> list[Observation]:
    path = Path(path)
    snapshot, digest, generated = _read(path)
    if snapshot.get("_estimated") is not True:
        raise ValueError(f"{path}: not a synthetic scenario (_estimated must be true)")
    trace = snapshot["provenance_trace"][0]
    rows: list[Observation] = []
    for key, series in snapshot["series"].items():
        source = SourceRef(source_id=f"scenario:{path.stem}:{key}", storage_uri=path.as_posix(),
                           artifact_sha256=digest, generator_id=trace.get("generator"), seed=snapshot.get("seed"))
        for date, number in zip(snapshot["dates"], series["values"]):
            rows.append(Observation(
                instrument_id=f"scenario:{key}", field="close", kind=ValueKind.SYNTHETIC,
                unit=series["unit"] or "index", source=source, flags=(f"series:{key}",),
                times=TimeAxes(valid_time=_day(date), recorded_time=recorded_time or generated),
                **_value(number),
            ))
    return rows
