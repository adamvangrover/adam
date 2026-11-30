"""Read-only access to the committed observed market path (``docs/PROVENANCE.md`` §2b).

Agents use it as a deterministic, offline fallback when a live provider is unavailable. Values are
published daily closes; ``ObservedSeries.provenance`` records where they came from.
"""

from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
CONFIG = "config/observed/2026H2_observed.yaml"
SNAPSHOT = "data/observed/2026H2_observed.json"


class ObservedSeries(BaseModel):
    name: str
    dates: List[date]
    closes: List[float]
    provenance: Dict[str, Any]


@lru_cache(maxsize=1)
def _load() -> tuple[Dict[str, Any], Dict[str, Any]]:
    cfg = yaml.safe_load((ROOT / CONFIG).read_text())
    return cfg, json.loads((ROOT / SNAPSHOT).read_text())


def series_for_symbol(symbol: str) -> Optional[str]:
    """Series name whose ``symbols`` (in ``CONFIG``) include ``symbol``, else ``None``."""
    cfg, _ = _load()
    wanted = symbol.upper()
    for name, spec in cfg["series"].items():
        if wanted in (s.upper() for s in spec.get("symbols", [])):
            return name
    return None


def load_series(symbol: str) -> Optional[ObservedSeries]:
    """Observed closes for ``symbol``, or ``None`` when no configured series maps to it."""
    name = series_for_symbol(symbol)
    if name is None:
        return None
    _, snap = _load()
    s = snap["series"][name]
    trace = snap["provenance_trace"][0]
    return ObservedSeries(
        name=name,
        dates=snap["dates"],
        closes=s["values"],
        provenance={
            "source_data_object": SNAPSHOT,
            "series": name,
            "source": s["source"],
            "last_observation": s["last_observation"],
            "filled": s["filled"],
            "retrieved_at": trace["timestamp"],
            "content_hash": trace["content_hash"],
            "_estimated": snap["_estimated"],
        },
    )
