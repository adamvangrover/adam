"""Read-only access to the committed observed market path (``docs/PROVENANCE.md`` §2b).

Agents use it as a deterministic, offline fallback when a live provider is unavailable. Values are
published daily closes; ``ObservedSeries.provenance`` records where they came from.
"""

from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def series_for_symbol(symbol: str) -> Tuple[Optional[str], bool]:
    """``(series, is_proxy)``: the series listing ``symbol`` under ``symbols`` (same instrument) or
    ``proxies`` (a different instrument), else ``(None, False)``."""
    cfg, _ = _load()
    wanted = symbol.upper()
    for name, spec in cfg["series"].items():
        for key in ("symbols", "proxies"):
            if wanted in (s.upper() for s in spec.get(key, [])):
                return name, key == "proxies"
    return None, False


def load_series(symbol: str, allow_proxy: bool = True) -> Optional[ObservedSeries]:
    """Observed closes for ``symbol``; ``None`` when nothing maps to it (or only a proxy and
    ``allow_proxy`` is false)."""
    name, proxy = series_for_symbol(symbol)
    if name is None or (proxy and not allow_proxy):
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
            "requested_symbol": symbol,
            "analyzed_instrument": s["source"]["id"],
            "proxy": proxy,
            "source": s["source"],
            "as_of": snap["dates"][-1],
            "latest_provider_observation": s["last_observation"],
            "filled": s["filled"],
            "retrieved_at": trace["timestamp"],
            "content_hash": trace["content_hash"],
            "_estimated": snap["_estimated"],
        },
    )
