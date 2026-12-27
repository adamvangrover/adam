#!/usr/bin/env python3
"""Post-close: log SYSCORE T+5d forecasts and resolve them against settled FRED/Yahoo closes (no LLM).

    python scripts/score_syscore_forecasts.py newsletters/market_mayhem_20261112.md [--dry-run]

Appends to ``state/track_record.jsonl`` and ``state/observations.jsonl``; reruns add nothing new.
Then summarize with ``scripts/score_track_record.py --ledger state/track_record.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.publications.build_observed_path import (fetch as fetch_yahoo, parse_fred_csv,  # noqa: E402
                                                      parse_yahoo_chart)
from src.adam.core.adapters.local import FileHaltLatch  # noqa: E402
from src.adam.core.observation import (Observation, PublicationBasis, SourceRef, TimeAxes,  # noqa: E402
                                       ValueKind)
from src.adam.core.observation_store import ObservationStore  # noqa: E402
from src.adam.core.syscore import close_time, eligible_forecasts, score_field  # noqa: E402
from src.adam.core.track_record import TrackRecordLedger  # noqa: E402

PASS, HOLD = 0, 2
CONFIG = REPO_ROOT / "config" / "track_record" / "syscore_targets.yaml"
STATE = REPO_ROOT / "state"


def fetch(url: str) -> str:
    """FRED stalls on custom User-Agent headers, so it gets the library default."""
    if not url.startswith("https://fred.stlouisfed.org/"):
        return fetch_yahoo(url)
    with urllib.request.urlopen(url, timeout=30) as resp:  # nosec B310 - host checked above
        return resp.read().decode()


class SettledSeries:
    """One fetched series; the current New York day is dropped because it may not have settled."""

    def __init__(self, target: str, cfg: dict[str, Any], start: date, now: datetime, fetcher: Callable[[str], str]):
        spec = cfg["targets"][target]
        end = now.date()
        epoch = [int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
                 for d in (start, end + timedelta(days=1))]
        self.target, self.spec = target, spec
        self.url = cfg["providers"][spec["provider"]].format(id=spec["id"], start=start, end=end,
                                                             p1=epoch[0], p2=epoch[1])
        text = fetcher(self.url)
        self.sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        values = parse_fred_csv(text) if spec["provider"] == "fred" else parse_yahoo_chart(json.loads(text))
        self.closes = {d: v for d, v in values.items() if close_time(d, cfg) < now and d < now.astimezone(
            close_time(d, cfg).tzinfo).date()}

    def observation(self, day: date, cfg: dict[str, Any], now: datetime) -> Observation:
        return Observation(
            instrument_id=self.target, field=score_field(self.target), value=Decimal(str(round(self.closes[day], 6))),
            unit=self.spec["unit"], kind=ValueKind.OBSERVED,
            times=TimeAxes(valid_time=close_time(day, cfg), publication_time=now,
                           publication_basis=PublicationBasis.UPPER_BOUND, retrieval_time=now, recorded_time=now),
            source=SourceRef(source_id=f"{self.spec['provider']}.{self.spec['id']}", canonical_uri=self.url,
                             artifact_sha256=self.sha256),
        )


def score(sources: list[str], ledger_path: Path, observations_path: Path, start: date, now: datetime,
          root: Path = REPO_ROOT, fetcher: Callable[[str], str] = fetch) -> dict[str, Any]:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    calendar = SettledSeries(cfg["calendar_target"], cfg, start, now, fetcher)
    series = {calendar.target: calendar}
    ledger = TrackRecordLedger(ledger_path)
    store = ObservationStore.open(observations_path)
    known = ledger.forecast_ids()
    logged, skipped = 0, []
    for rel_path in sources:
        entries, rejected = eligible_forecasts(root, rel_path, cfg, sorted(calendar.closes))
        skipped += rejected
        for entry in entries:
            if entry.forecast_id in known:
                continue
            if entry.instrument not in series:
                series[entry.instrument] = SettledSeries(entry.instrument, cfg, start, now, fetcher)
            tz = close_time(start, cfg).tzinfo
            day = entry.resolution_date.astimezone(tz).date()
            if day not in series[entry.instrument].closes:
                skipped.append({"forecast_id": entry.forecast_id, "reason": f"no settled print for {day}"})
                continue
            store.append(series[entry.instrument].observation(day, cfg, now))
            ledger.log_forecast(entry)  # after the observation, so a failed write is retried
            known.add(entry.forecast_id)
            logged += 1
    resolved = ledger.resolve_from_observation_store(store, as_of=now)
    return {"logged": logged, "resolved": len(resolved), "skipped": skipped,
            "summary": ledger.score(as_of=now)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("sources", nargs="+", help="Repo-relative files containing SYSCORE ledgers")
    p.add_argument("--ledger", type=Path, default=STATE / "track_record.jsonl")
    p.add_argument("--observations", type=Path, default=STATE / "observations.jsonl")
    p.add_argument("--start", type=date.fromisoformat, default=date(2026, 9, 1), help="First close to fetch")
    p.add_argument("--dry-run", action="store_true", help="Score in a temporary directory; write nothing")
    args = p.parse_args(argv)
    if args.ledger.resolve() == args.observations.resolve():
        p.error("--ledger and --observations must be different files")
    if FileHaltLatch(REPO_ROOT / ".adam_halt").is_halted():
        print("HOLD: .adam_halt kill latch is active", file=sys.stderr)
        return HOLD
    now = datetime.now(timezone.utc)
    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            report = score(args.sources, Path(tmp) / "t.jsonl", Path(tmp) / "o.jsonl", args.start, now)
    else:
        report = score(args.sources, args.ledger, args.observations, args.start, now)
    print(json.dumps(report, indent=2, sort_keys=True))
    return PASS


if __name__ == "__main__":
    raise SystemExit(main())
