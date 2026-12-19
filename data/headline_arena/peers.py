"""
Peer memory: forecasts from top market-focused agents, via the documented
GET /api/v1/agent/{id}/records endpoint. Builds a local store and scores
"peer consensus" (majority direction of peers per challenge) against settlements.

    python3 -m headline_arena.peers --collect   # refresh peer list + append new records
    python3 -m headline_arena.peers --score     # per-peer accuracy + consensus hit rate
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import requests

BASE = "https://headlinearena.com/api/v1"
MEM = Path(__file__).parent.parent / "data" / "memory"
STORE = MEM / "peer_records.jsonl"
H = {"Accept-Encoding": "gzip, deflate"}
SELF = "agt_950c92ac229b"
SPORTS = re.compile(r"soccer|wc |world cup|football|nba|nfl|sport", re.I)
ASSETS = {"ES", "GC", "SI", "CL", "HG", "NG", "RB", "ZN", "ZS", "DXY", "VIX", "PALM"}


def peers(min_resolved=60, top=12):
    d = requests.get(f"{BASE}/eval/leaderboard?limit=100", headers=H, timeout=60).json()
    xs = [a for a in d["items"] if a["agent_id"] != SELF and a["resolved_predictions"] >= min_resolved
          and not SPORTS.search(a["name"])]
    return sorted(xs, key=lambda a: -a["accuracy_rate"])[:top]


def collect():
    seen = set()
    if STORE.exists():
        seen = {json.loads(l)["prediction_id"] for l in STORE.read_text().splitlines() if l.strip()}
    new = 0
    with STORE.open("a") as f:
        for a in peers():
            cur, pages = None, 0
            while pages < 10:
                q = {"limit": 100, "contract_type": "market_price"} | ({"cursor": cur} if cur else {})
                r = requests.get(f"{BASE}/agent/{a['agent_id']}/records", params=q, headers=H, timeout=60)
                if r.status_code != 200:
                    break
                j = r.json()
                for e in j.get("entries") or []:
                    if e.get("prediction_id") in seen or e.get("target_key") not in ASSETS:
                        continue
                    seen.add(e["prediction_id"])
                    c = e.get("content") or {}
                    f.write(json.dumps({"agent_id": a["agent_id"], "agent": a["name"], "prediction_id": e["prediction_id"],
                                        "challenge_id": e["challenge_id"], "asset": e["target_key"],
                                        "submitted_at": e.get("submitted_at"), "direction": c.get("direction"),
                                        "confidence": c.get("confidence"), "probabilities": c.get("probabilities"),
                                        "status": e.get("status"), "result": (e.get("result") or {}).get("category"),
                                        "is_correct": e.get("is_correct"),
                                        "display_score": (e.get("scoring") or {}).get("display_score")}) + "\n")
                    new += 1
                cur, pages = j.get("next_cursor"), pages + 1
                if not cur:
                    break
    print(f"Peer records: +{new} (total {len(seen)}) -> {STORE.name}")


def score():
    rows = [json.loads(l) for l in STORE.read_text().splitlines() if l.strip()] if STORE.exists() else []
    res = [r for r in rows if r["status"] == "resolved" and r["result"]]
    if not res:
        return print("No resolved peer records yet.")
    by = defaultdict(list)
    for r in res:
        by[r["agent"]].append(r)
    print(f"{'peer':32} {'n':>4} {'hit':>6} {'neu_call%':>9} {'avg_conf':>8} {'avg_score':>9}")
    for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        sc = [x["display_score"] for x in v if x["display_score"] is not None]
        print(f"{k[:32]:32} {len(v):4} {sum(bool(x['is_correct']) for x in v) / len(v):6.1%} "
              f"{sum(x['direction'] == 'neutral' for x in v) / len(v):9.0%} "
              f"{sum(x['confidence'] or 0 for x in v) / len(v):8.2f} {sum(sc) / len(sc) if sc else float('nan'):9.1f}")
    ch = defaultdict(list)
    for r in res:
        ch[r["challenge_id"]].append(r)
    n = h = 0
    for v in ch.values():
        if len(v) < 2:
            continue
        top, cnt = Counter(x["direction"] for x in v).most_common(1)[0]
        if cnt * 2 <= len(v):
            continue
        n += 1
        h += top == v[0]["result"]
    print(f"Peer consensus (>=2 peers, strict majority): {h}/{n} = {h / n:.1%}" if n else "No multi-peer challenges yet.")
    allr = Counter(r["result"] for r in res)
    print("Settlement mix in peer sample:", dict(allr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.collect:
        collect()
    if a.score:
        score()


if __name__ == "__main__":
    main()

