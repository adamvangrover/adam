"""Read ``headline_arena_forecasts_t5d`` from SYSCORE ledgers as typed ``ForecastEntry`` rows.

Only forecasts whose source file was committed before the resolution time are eligible: the text is read
from that commit, never from the working tree, so later edits cannot change what is scored.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import date, datetime, time
from pathlib import Path
from statistics import NormalDist
from typing import Any, Iterator, Optional, Sequence
from zoneinfo import ZoneInfo

from src.adam.core.track_record import ForecastEntry

FORECAST_KEY = "headline_arena_forecasts_t5d"
_JSON_BLOCK = re.compile(r"```json\s*\n(.*?)\n\s*```", re.DOTALL)


def extract_ledgers(text: str) -> Iterator[dict[str, Any]]:
    """Yield every SYSCORE ledger with T+5d forecasts, from a JSON document or fenced ``json`` blocks."""
    blocks = [text] if text.lstrip().startswith("{") else _JSON_BLOCK.findall(text)
    for block in blocks:
        try:
            doc = json.loads(block)
        except ValueError:
            continue
        if isinstance(doc, dict) and str(doc.get("ledger_id", "")).endswith("-SYSCORE") and doc.get(FORECAST_KEY):
            yield doc


def score_field(target: str) -> str:
    """Per-instrument field name: the scorer averages CRPS by target, and units must not be mixed."""
    return f"{target}.close"


def close_time(day: date, cfg: dict[str, Any]) -> datetime:
    close = cfg["market_close"]
    return datetime.combine(day, time.fromisoformat(close["time"]), tzinfo=ZoneInfo(close["timezone"]))


def resolution_day(issued_at: datetime, trading_days: Sequence[date], horizon: int, tz: str) -> Optional[date]:
    """The ``horizon``-th trading day after the issue date; None until that day has printed."""
    issue_day = issued_at.astimezone(ZoneInfo(tz)).date()
    if not trading_days or min(trading_days) > issue_day:
        raise ValueError(f"trading calendar must start on or before the issue date {issue_day}")
    later = sorted(d for d in set(trading_days) if d > issue_day)
    return later[horizon - 1] if len(later) >= horizon else None


def gaussian_ensemble(mean: float, sigma: float, size: int) -> list[float]:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    dist = NormalDist(mean, sigma)
    return [round(dist.inv_cdf((i + 0.5) / size), 6) for i in range(size)]


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def committed_versions(root: Path, rel_path: str) -> list[tuple[str, datetime]]:
    """(commit, commit time) for every version of ``rel_path``, newest first."""
    out = _git(root, "log", "--format=%H %cI", "--", rel_path)
    return [(sha, datetime.fromisoformat(ts)) for sha, ts in (line.split() for line in out.splitlines())]


def read_at(root: Path, commit: str, rel_path: str) -> str:
    return _git(root, "show", f"{commit}:{rel_path}")


def eligible_forecasts(
    root: Path, rel_path: str, cfg: dict[str, Any], trading_days: Sequence[date]
) -> tuple[list[ForecastEntry], list[dict[str, str]]]:
    """Forecasts that can be scored, plus one ``{forecast_id, reason}`` row for each that cannot."""
    entries: list[ForecastEntry] = []
    skipped: list[dict[str, str]] = []
    seen: set[str] = set()
    tz = cfg["market_close"]["timezone"]
    for commit, committed_at in committed_versions(root, rel_path):
        try:
            text = read_at(root, commit, rel_path)
        except subprocess.CalledProcessError:  # the commit deleted the file
            continue
        for ledger in extract_ledgers(text):
            ledger_id = ledger["ledger_id"]
            if ledger_id in seen:
                continue
            issued_at = datetime.fromisoformat(ledger["timestamp"])
            if issued_at.tzinfo is None:
                raise ValueError(f"{ledger_id}: timestamp must include a UTC offset")
            day = resolution_day(issued_at, trading_days, cfg["horizon_trading_days"], tz)
            if day is not None and committed_at >= close_time(day, cfg):
                continue  # try an older version
            seen.add(ledger_id)
            for row in ledger[FORECAST_KEY]:
                forecast_id = f"{ledger_id}:{row['target']}"
                reason = "resolution day has not printed" if day is None else cfg["unscored"].get(row["target"])
                if reason is None and row["target"] not in cfg["targets"]:
                    reason = "target not mapped"
                if reason:
                    skipped.append({"forecast_id": forecast_id, "reason": reason})
                    continue
                entries.append(ForecastEntry(
                    forecast_id=forecast_id, agent_id=cfg["agent_id"], model_family=cfg["model_family"],
                    instrument=row["target"], target=score_field(row["target"]), kind="continuous",
                    ensemble=gaussian_ensemble(row["forecast"], row["sigma"], cfg["ensemble_size"]),
                    issued_at=issued_at, resolution_date=close_time(day, cfg),
                    artifact_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    tags=[f"commit:{commit}", f"path:{rel_path}"],
                ))
    if not seen:
        skipped.append({"forecast_id": rel_path, "reason": "no SYSCORE ledger committed before its resolution"})
    return entries, skipped
