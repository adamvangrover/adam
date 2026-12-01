"""Build the committed observed market path ``data/observed/2026H2_observed.json``.

Fetches published daily closes (config/observed/2026H2_observed.yaml) from FRED and Yahoo Finance and
aligns them on the calendar series' trading days. A series without a print on a calendar day carries its
last print forward; the count is recorded per series in ``filled``. Output has the same shape as the
synthetic path (``core.publication.backfill.ScenarioPath``) and is ``_estimated: false``.

    python scripts/publications/build_observed_path.py [--config ...] [--out ...]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "observed" / "2026H2_observed.yaml"
DEFAULT_OUT = ROOT / "data" / "observed" / "2026H2_observed.json"
GENERATOR = "scripts/publications/build_observed_path.py"
VERSION = "1.0.0"
LABEL = "Observed daily closes (FRED, Yahoo Finance). Not investment advice."

Observations = Dict[date, float]


def parse_fred_csv(text: str) -> Observations:
    rows = csv.reader(io.StringIO(text))
    next(rows, None)
    return {date.fromisoformat(d): float(v) for d, v in rows if v not in ("", ".")}


def parse_yahoo_chart(payload: dict) -> Observations:
    result = payload["chart"]["result"][0]
    tz = ZoneInfo(result["meta"].get("exchangeTimezoneName", "UTC"))
    closes = result["indicators"]["quote"][0]["close"]
    return {datetime.fromtimestamp(ts, tz).date(): float(c)
            for ts, c in zip(result["timestamp"], closes) if c is not None}


def source_url(cfg: dict, spec: dict) -> str:
    start, end = (date.fromisoformat(cfg["fetch"][k]) for k in ("start", "end"))
    epoch = lambda d: int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())  # noqa: E731
    return cfg["providers"][spec["provider"]]["url"].format(
        id=spec["id"], start=start, end=end, p1=epoch(start), p2=epoch(end + timedelta(days=1)))


def fetch(url: str) -> str:
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-https source URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (adam publications)"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # nosec B310 - https only, hosts fixed in config
        return resp.read().decode()


def observe(cfg: dict, spec: dict, get: Callable[[str], str] = fetch) -> Observations:
    text = get(source_url(cfg, spec))
    return parse_fred_csv(text) if spec["provider"] == "fred" else parse_yahoo_chart(json.loads(text))


def align(cfg: dict, observed: Dict[str, Observations]) -> dict:
    """Payload over the calendar series' days; other series carry their last print forward."""
    start, end = (date.fromisoformat(cfg["fetch"][k]) for k in ("start", "end"))
    days = sorted(d for d in observed[cfg["calendar"]] if start <= d <= end)
    series = {}
    for name, spec in cfg["series"].items():
        obs, values, filled, last = observed[name], [], 0, None
        prior = sorted(d for d in obs if d < days[0])
        if prior:
            last = obs[prior[-1]]
        for d in days:
            if d in obs:
                last = obs[d]
            else:
                filled += 1
            if last is None:
                raise ValueError(f"{name}: no observation on or before {d}")
            values.append(round(last * spec.get("scale", 1), spec["decimals"]))
        series[name] = {"label": spec["label"], "unit": spec["unit"], "values": values, "filled": filled,
                        "last_observation": max(d for d in obs if d <= end).isoformat(),
                        "source": {"provider": spec["provider"], "id": spec["id"], "url": source_url(cfg, spec)}}
    return {"dates": [d.isoformat() for d in days], "series": series}


def build(cfg: dict, config_ref: str, observed: Dict[str, Observations], fetched_at: str) -> dict:
    body = align(cfg, observed)
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return {"_estimated": False, "label": LABEL, **body,
            "provenance_trace": [{"generator": GENERATOR, "inputs": [config_ref], "timestamp": fetched_at,
                                  "version": VERSION, "content_hash": digest}]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    observed = {name: observe(cfg, spec) for name, spec in cfg["series"].items()}
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = build(cfg, args.config.resolve().relative_to(ROOT).as_posix(), observed, fetched_at)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out.relative_to(ROOT)}: {len(out['dates'])} days, "
          + ", ".join(f"{k} filled={v['filled']}" for k, v in out["series"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
