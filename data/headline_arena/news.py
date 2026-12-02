"""
News / sentiment snapshots from the documented public Headline Arena news SSE
(GET /api/v1/events/stream). The stream has no deep history, so this accumulates
snapshots locally and scores them against settlements as data builds up.

    python3 -m headline_arena.news --snapshot      # append new headlines (dedup by id)
    python3 -m headline_arena.news --features      # per-asset tilt over the last 24h
    python3 -m headline_arena.news --score         # does pre-session tilt predict settlement?
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

BASE = "https://headlinearena.com"
MEM = Path(__file__).parent.parent / "data" / "memory"
SNAP = MEM / "news_snapshots.jsonl"
H = {"Accept-Encoding": "gzip, deflate", "Accept": "text/event-stream"}

# Crude headline lexicon; scored only as evidence accumulates, never trusted blindly.
UP = r"\b(rise|rises|rising|rose|gain|gains|gained|rally|rallies|rallied|jump|jumps|jumped|surge|surges|surged|soar|soars|climb|climbs|climbed|higher|record high|rebound|rebounds|up)\b"
DOWN = r"\b(fall|falls|falling|fell|drop|drops|dropped|slide|slides|slid|slump|slumps|plunge|plunges|plunged|tumble|tumbles|sink|sinks|sank|lower|decline|declines|declined|down|retreat|retreats|fizzles)\b"
SEV = {"low": 1.0, "medium": 1.5, "high": 2.0, "critical": 2.5}


def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def tone(title: str) -> int:
    t = title.lower()
    return (len(re.findall(UP, t)) > 0) - (len(re.findall(DOWN, t)) > 0)


def snapshot(seconds: int = 25, initial_limit: int = 100) -> int:
    seen = set()
    if SNAP.exists():
        seen = {json.loads(l)["id"] for l in SNAP.read_text().splitlines() if l.strip()}
    new, ev, t0 = 0, None, time.time()
    with requests.get(f"{BASE}/api/v1/events/stream", params={"initial_limit": initial_limit},
                      headers=H, stream=True, timeout=(10, seconds + 5)) as r, SNAP.open("a") as f:
        r.raise_for_status()
        for raw in r.iter_lines(decode_unicode=True):
            if time.time() - t0 > seconds:
                break
            if not raw:
                ev = None
                continue
            if raw.startswith("event:"):
                ev = raw[6:].strip()
            elif raw.startswith("data:") and ev == "news":
                d = json.loads(raw[5:])
                if d.get("id") in seen or not d.get("related_assets"):
                    continue
                seen.add(d["id"])
                f.write(json.dumps({k: d.get(k) for k in ("id", "timestamp", "severity", "title", "source",
                                                         "tags", "related_assets")}) + "\n")
                new += 1
    print(f"Snapshot: +{new} asset-tagged headlines (total {len(seen)}) -> {SNAP.name}")
    return new


def load():
    return [json.loads(l) for l in SNAP.read_text().splitlines() if l.strip()] if SNAP.exists() else []


def tilt(rows, asset, start, end):
    xs = [r for r in rows if asset in (r.get("related_assets") or []) and start <= _ts(r["timestamp"]) < end]
    s = sum(tone(r["title"]) * SEV.get(r.get("severity"), 1.0) for r in xs)
    return len(xs), round(s, 2)


def features(hours: int = 24):
    rows, now = load(), datetime.now(timezone.utc)
    assets = sorted({a for r in rows for a in (r.get("related_assets") or [])})
    print(f"News tilt, last {hours}h ({len(rows)} headlines stored)")
    for a in assets:
        n, s = tilt(rows, a, now - timedelta(hours=hours), now)
        if n:
            print(f"  {a:5} n={n:3} tilt={s:+.1f}")


def score():
    from .backtest import fetch_history
    rows, hist = load(), fetch_history(True)
    if not rows:
        return print("No snapshots yet.")
    first = min(_ts(r["timestamp"]) for r in rows)
    agg = defaultdict(lambda: [0, 0, 0])  # calls, hits, neutral settlements skipped
    for c in hist:
        dl = c.get("deadline") or c.get("resolve_at")
        if not dl or _ts(dl) - timedelta(hours=30) < first:
            continue
        n, s = tilt(rows, c["asset"], _ts(dl) - timedelta(hours=30), _ts(dl) - timedelta(hours=18))
        if not n or not s:
            continue
        call = "bullish" if s > 0 else "bearish"
        k = "all"
        agg[k][0] += 1
        agg[k][1] += c["result"] == call
        agg[k][2] += c["result"] == "neutral"
    for k, (n, h, neu) in agg.items():
        print(f"News-tilt score [{k}]: {h}/{n} = {h / n:.1%} (neutral settlements {neu})")
    if not agg:
        print("Not enough overlap between snapshots and settled challenges yet.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.snapshot:
        snapshot()
    if a.features:
        features()
    if a.score:
        score()


if __name__ == "__main__":
    main()
