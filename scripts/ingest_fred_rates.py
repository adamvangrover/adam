#!/usr/bin/env python3
"""Post-close: append new and revised FRED rates to state/observations.jsonl (no LLM, not part of h_ver).

    python scripts/ingest_fred_rates.py [--start YYYY-MM-DD] [--dry-run]

A revised value is a new row that names the row it replaces; nothing is edited. Reruns add nothing new.
If any series cannot be read, nothing is written and the next run catches up.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adam.core.adapters.local import FileHaltLatch  # noqa: E402
from src.adam.core.observation import Observation, PublicationBasis, SourceRef, TimeAxes, ValueKind  # noqa: E402
from src.adam.core.observation_store import ObservationStore, StoreIntegrityError  # noqa: E402
from src.adam.core.syscore import close_time, score_field  # noqa: E402

PASS, HOLD, FAIL = 0, 2, 4
CONFIG = REPO_ROOT / "config" / "market_rates" / "fred_daily.yaml"
STORE = REPO_ROOT / "state" / "observations.jsonl"
CSV_ROW = re.compile(r"^(\d{4}-\d{2}-\d{2}),(-?\d+(?:\.\d+)?)\s*$", re.MULTILINE)
TABLE_ROW = re.compile(r"<th[^>]*>\s*(\d{4}-\d{2}-\d{2})\s*</th>\s*<td[^>]*>\s*(-?\d+(?:\.\d+)?)\s*</td>")


def fetch(url: str) -> str:
    """FRED stalls on custom User-Agent headers, so it gets the library default."""
    if not url.startswith("https://fred.stlouisfed.org/"):
        raise ValueError(f"not a FRED URL: {url}")
    with urllib.request.urlopen(url, timeout=30) as resp:  # nosec B310 - host checked above
        return resp.read().decode()


def read_series(series_id: str, start: date, end: date, cfg: dict[str, Any],
                fetcher: Callable[[str], str]) -> tuple[dict[date, Decimal], str, str]:
    """(values by day, URL used, SHA-256 of the response). Days FRED leaves blank are skipped."""
    problems = []
    for name, row in (("csv", CSV_ROW), ("table", TABLE_ROW)):
        url = cfg["urls"][name].format(id=series_id, start=start, end=end)
        try:
            text = fetcher(url)
        except OSError as exc:
            problems.append(f"{name}: {exc}")
            continue
        values = {date.fromisoformat(d): Decimal(v) for d, v in row.findall(text)}
        values = {d: v for d, v in values.items() if start <= d <= end}
        if values:
            return values, url, hashlib.sha256(text.encode("utf-8")).hexdigest()
        problems.append(f"{name}: no values from {start} to {end}")
    raise ValueError(f"{series_id}: {'; '.join(problems)}")


def ingest(store_path: Path, cfg: dict[str, Any], now: datetime, start: date | None = None,
           fetcher: Callable[[str], str] = fetch, dry_run: bool = False) -> list[dict[str, Any]]:
    """Append what changed; returns one entry per new row."""
    tz = ZoneInfo(cfg["market_close"]["timezone"])
    end = now.astimezone(tz).date()
    start = start or end - timedelta(days=cfg["lookback_days"])
    fetched = {name: read_series(spec["id"], start, end, cfg, fetcher) for name, spec in cfg["series"].items()}
    store = ObservationStore.open(store_path)
    rows, changes = [], []
    for name, (values, url, digest) in fetched.items():
        spec, field = cfg["series"][name], score_field(name)
        stored = {o.times.valid_time.astimezone(tz).date(): o for o in store.series(name, field, now, axis="system")}
        for day, value in sorted(values.items()):
            old = stored.get(day)
            if close_time(day, cfg) > now or (old is not None and old.value == value):
                continue
            rows.append(Observation(
                instrument_id=name, field=field, value=value, unit=spec["unit"], kind=ValueKind.OBSERVED,
                supersedes=old.observation_id if old else None,
                times=TimeAxes(valid_time=close_time(day, cfg), publication_time=now,
                               publication_basis=PublicationBasis.UPPER_BOUND, retrieval_time=now, recorded_time=now),
                source=SourceRef(source_id=f"fred.{spec['id']}", canonical_uri=url, artifact_sha256=digest)))
            changes.append({"series": spec["id"], "date": day.isoformat(), "value": str(value),
                            "replaces": str(old.value) if old else None})
    if not dry_run:
        store.extend(rows)
    return changes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat, help="first day to check; default 45 days ago")
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--dry-run", action="store_true", help="show changes; write nothing")
    args = parser.parse_args(argv)
    if FileHaltLatch(REPO_ROOT / ".adam_halt").is_halted():
        print("HOLD: halt latch is active", file=sys.stderr)
        return HOLD
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    try:
        changes = ingest(args.store, cfg, datetime.now(timezone.utc), args.start, dry_run=args.dry_run)
    except (OSError, ValueError, StoreIntegrityError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return FAIL
    print(json.dumps({"added": len(changes), "revised": [c for c in changes if c["replaces"]], "rows": changes}, indent=2))
    return PASS


if __name__ == "__main__":
    sys.exit(main())
