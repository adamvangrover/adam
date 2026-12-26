#!/usr/bin/env python3
"""CAPTURE_PASS1: capture a bitemporal afos-bitemporal-v1.0 golden market snapshot.

Supports deterministic ``--fixture`` / ``--dry-run`` mode (default, safe in CI with zero live
network calls) and ``--live`` mode pulling public feeds (FRED, Stooq/yfinance, Coinbase/CoinGecko,
and Federal Reserve RSS catalysts). Emits schema-valid NDJSON with ``ts_event``/``ts_recv``
bitemporal stamps and Pass-1 settlement tags, writes ``snapshots/<snapshot_id>/v1/snapshot.jsonl``
plus ``manifest.sha256``, and verifies the archive via ``evals/runner/eval_assurance_gate.py``.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.runner.eval_assurance_gate import (  # noqa: E402
    AssuranceGateError,
    EXIT_HARD_ABORT,
    ManifestError,
)
from scripts.apply_loop_bundle import (  # noqa: E402
    DEFAULT_SNAPSHOTS_DIR,
    Pass2FirewallError,
    SCHEMA_VERSION,
    SchemaValidationError,
    serialize_ndjson,
    validate_ndjson_records,
    verify_publish_seal,
    write_revision_and_manifest,
)

USER_AGENT = "ADAM-Golden-Snapshot/1.0 (+https://github.com/adamvangrover/adam)"


def _http_get_text(url: str, timeout: int = 12) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read().decode("utf-8", errors="replace")


def _fetch_fred_latest(series_id: str) -> tuple[float, str, str]:
    urls = (
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}",
        f"https://fred.stlouisfed.org/data/{series_id}.txt",
    )
    for url in urls:
        try:
            body = _http_get_text(url)
        except Exception:
            continue
        rows = [r for r in csv.reader(io.StringIO(body)) if len(r) >= 2]
        for row in reversed(rows):
            date_s, val_s = row[0].strip(), row[1].strip()
            if len(date_s) == 10 and date_s[4] == "-" and val_s not in ("", "."):
                try:
                    return float(val_s), date_s, f"FRED:{series_id}"
                except ValueError:
                    continue
    raise RuntimeError(f"FRED series unavailable: {series_id}")


def _fetch_stooq_latest(stooq_sym: str) -> tuple[float, str, str]:
    url = f"https://stooq.com/q/l/?s={stooq_sym}&f=sd2t2ohlcv&h&e=csv"
    body = _http_get_text(url)
    rows = list(csv.DictReader(io.StringIO(body)))
    if not rows:
        raise RuntimeError(f"Stooq returned no rows for {stooq_sym}")
    row = rows[0]
    close_s = (row.get("Close") or "").strip()
    date_s = (row.get("Date") or "").strip()
    if not close_s or close_s == "N/D" or not date_s or date_s == "N/D":
        raise RuntimeError(f"Stooq returned N/D for {stooq_sym}")
    return float(close_s), date_s, f"STOOQ:{stooq_sym.upper()}"


def _fetch_coinbase_spot(pair: str) -> tuple[float, str, str]:
    try:
        data = json.loads(_http_get_text(f"https://api.coinbase.com/v2/prices/{pair}/spot"))
        amt = float(data["data"]["amount"])
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return amt, ts, f"COINBASE:{pair}"
    except Exception:
        cg_id = "bitcoin" if pair.startswith("BTC") else "ethereum"
        url = f"https://api.coingecko.com/api/v3/simple/price?ids={cg_id}&vs_currencies=usd"
        data = json.loads(_http_get_text(url))
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return float(data[cg_id]["usd"]), ts, f"COINGECKO:{cg_id}"


def _parse_rss_pub_date(item: Optional[ET.Element], fallback_date: str) -> str:
    if item is None:
        return fallback_date
    for tag in ("pubDate", "{http://purl.org/dc/elements/1.1/}date", "published", "updated"):
        raw = (item.findtext(tag) or "").strip()
        if not raw:
            continue
        try:
            dt = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            try:
                dt = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
            except ValueError:
                continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return fallback_date


def _fetch_rss_catalyst(feed_url: str, symbol: str, source_tag: str, ts_recv: str) -> Dict[str, Any]:
    body = _http_get_text(feed_url)
    root = ET.fromstring(body)
    item = root.find(".//item")
    title = (item.findtext("title") or "No headline").strip() if item is not None else "No headline"
    ts_event = _parse_rss_pub_date(item, ts_recv[:10])
    return {
        "record_type": "feed",
        "symbol": symbol,
        "asset_class": "catalyst",
        "value": title[:240],
        "ts_event": ts_event,
        "ts_recv": ts_recv,
        "settlement": "FINAL",
        "source": source_tag,
        "catalyst_state": "RELEASED",
    }


def build_fixture_records(snapshot_id: str, ts_recv: str = "2026-12-22T21:00:00Z") -> List[Dict[str, Any]]:
    """Deterministic CI-safe Pass-1 fixture covering all 7 asset classes and quarantined tags."""
    header: Dict[str, Any] = {
        "record_type": "header",
        "schema_version": SCHEMA_VERSION,
        "snapshot_id": snapshot_id,
        "revision": 1,
        "mode": "CAPTURE_PASS1",
        "ts_recv": ts_recv,
        "pass_stage": "PASS1_RAW",
        "notes": "Deterministic CAPTURE_PASS1 fixture (offline CI mode)",
        "provenance": {"capture_mode": "fixture", "synthetic": True},
    }
    feeds: List[Dict[str, Any]] = [
        {
            "record_type": "feed",
            "symbol": "SPY",
            "asset_class": "equity",
            "value": 598.42,
            "ts_event": "2026-12-22T21:00:00Z",
            "ts_recv": ts_recv,
            "settlement": "SETTLED_T1",
            "source": "FIXTURE:STOOQ:SPY.US",
            "currency": "USD",
            "unit": "price",
        },
        {
            "record_type": "feed",
            "symbol": "DGS10",
            "asset_class": "rates",
            "value": 4.52,
            "ts_event": "2026-12-21",
            "ts_recv": ts_recv,
            "settlement": "INTRADAY_PENDING_H15",
            "source": "FIXTURE:FRED:DGS10",
            "unit": "pct",
        },
        {
            "record_type": "feed",
            "symbol": "DGS2",
            "asset_class": "rates",
            "value": 4.31,
            "ts_event": "2026-12-21",
            "ts_recv": ts_recv,
            "settlement": "LAG_FRED_H15",
            "source": "FIXTURE:FRED:DGS2",
            "unit": "pct",
        },
        {
            "record_type": "feed",
            "symbol": "HY_OAS",
            "asset_class": "credit",
            "value": 2.84,
            "ts_event": "2026-12-19",
            "ts_recv": ts_recv,
            "settlement": "LAG_FRED_T3",
            "source": "FIXTURE:FRED:BAMLH0A0HYM2",
            "unit": "pct",
        },
        {
            "record_type": "feed",
            "symbol": "DXY_BROAD",
            "asset_class": "fx",
            "value": 128.45,
            "ts_event": "2026-12-21",
            "ts_recv": ts_recv,
            "settlement": "STALE_T1",
            "source": "FIXTURE:FRED:DTWEXBGS",
            "unit": "index",
        },
        {
            "record_type": "feed",
            "symbol": "XAUUSD",
            "asset_class": "commodities",
            "value": 2624.80,
            "ts_event": "2026-12-20",
            "ts_recv": ts_recv,
            "settlement": "STALE_T2",
            "source": "FIXTURE:STOOQ:XAUUSD",
            "currency": "USD",
            "unit": "usd_per_oz",
        },
        {
            "record_type": "feed",
            "symbol": "BTC-USD",
            "asset_class": "crypto",
            "value": 96420.50,
            "ts_event": ts_recv,
            "ts_recv": ts_recv,
            "settlement": "FINAL",
            "source": "FIXTURE:COINBASE:BTC-USD",
            "currency": "USD",
            "unit": "price",
        },
        {
            "record_type": "feed",
            "symbol": "CATALYST:FED-RSS",
            "asset_class": "catalyst",
            "value": "Federal Reserve issues FOMC statement",
            "ts_event": "2026-12-22",
            "ts_recv": ts_recv,
            "settlement": "FINAL",
            "source": "FIXTURE:RSS:FEDERAL_RESERVE",
            "catalyst_state": "RELEASED",
        },
    ]
    return [header, *feeds]


def build_live_records(snapshot_id: str) -> List[Dict[str, Any]]:
    """Pull live public feeds (FRED, Stooq, Coinbase/CoinGecko, Fed RSS) for CAPTURE_PASS1."""
    ts_recv = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header: Dict[str, Any] = {
        "record_type": "header",
        "schema_version": SCHEMA_VERSION,
        "snapshot_id": snapshot_id,
        "revision": 1,
        "mode": "CAPTURE_PASS1",
        "ts_recv": ts_recv,
        "pass_stage": "PASS1_RAW",
    }
    feeds: List[Dict[str, Any]] = []
    for sym, stooq_sym, asset_cls, tag in (
        ("SPY", "spy.us", "equity", "SETTLED_T1"),
        ("XAUUSD", "xauusd", "commodities", "STALE_T1"),
    ):
        val, ts_ev, src = _fetch_stooq_latest(stooq_sym)
        feeds.append(
            {
                "record_type": "feed",
                "symbol": sym,
                "asset_class": asset_cls,
                "value": val,
                "ts_event": ts_ev,
                "ts_recv": ts_recv,
                "settlement": tag,
                "source": src,
            }
        )
    for sym, fred_id, asset_cls, tag in (
        ("DGS10", "DGS10", "rates", "LAG_FRED_H15"),
        ("DGS2", "DGS2", "rates", "LAG_FRED_H15"),
        ("HY_OAS", "BAMLH0A0HYM2", "credit", "LAG_FRED_T3"),
        ("DXY_BROAD", "DTWEXBGS", "fx", "STALE_T1"),
    ):
        val, ts_ev, src = _fetch_fred_latest(fred_id)
        feeds.append(
            {
                "record_type": "feed",
                "symbol": sym,
                "asset_class": asset_cls,
                "value": val,
                "ts_event": ts_ev,
                "ts_recv": ts_recv,
                "settlement": tag,
                "source": src,
            }
        )
    val, ts_ev, src = _fetch_coinbase_spot("BTC-USD")
    feeds.append(
        {
            "record_type": "feed",
            "symbol": "BTC-USD",
            "asset_class": "crypto",
            "value": val,
            "ts_event": ts_ev,
            "ts_recv": ts_recv,
            "settlement": "FINAL",
            "source": src,
        }
    )
    feeds.append(
        _fetch_rss_catalyst(
            "https://www.federalreserve.gov/feeds/press_all.xml",
            "CATALYST:FED-RSS",
            "RSS:FEDERAL_RESERVE",
            ts_recv,
        )
    )
    return [header, *feeds]


def capture_golden_snapshot(
    snapshot_id: str,
    *,
    snapshots_root: Path = DEFAULT_SNAPSHOTS_DIR,
    root: Path = REPO_ROOT,
    live: bool = False,
    ts_recv: Optional[str] = None,
) -> Dict[str, Any]:
    """Run CAPTURE_PASS1, validate against schema, write ``v1/``, and verify manifest."""
    target_dir = snapshots_root / snapshot_id / "v1"
    if (target_dir / "snapshot.jsonl").exists() or (target_dir / "manifest.sha256").exists():
        raise Pass2FirewallError(
            f"PASS1_IMMUTABLE: refused to overwrite existing Pass-1 archive: {target_dir}"
        )
    records = (
        build_live_records(snapshot_id)
        if live
        else build_fixture_records(snapshot_id, ts_recv=ts_recv or "2026-12-22T21:00:00Z")
    )
    validate_ndjson_records(records)
    ndjson_text = serialize_ndjson(records)
    snapshot_path, manifest_path, digest = write_revision_and_manifest(
        target_dir, ndjson_text, root=root
    )
    pinned = verify_publish_seal(manifest_path, snapshot_path, root=root)
    return {
        "snapshot_id": snapshot_id,
        "revision": 1,
        "snapshot_path": snapshot_path,
        "manifest_path": manifest_path,
        "sha256": digest,
        "record_count": len(records),
        "verified_files": len(pinned),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CAPTURE_PASS1: capture afos-bitemporal-v1.0 snapshot.")
    p.add_argument(
        "--snapshot-id",
        default=datetime.now(timezone.utc).strftime("gs-%Y%m%d-%H%M%SZ"),
        help="Snapshot identifier (directory name under snapshots/)",
    )
    p.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)
    p.add_argument("--root", type=Path, default=REPO_ROOT)
    p.add_argument(
        "--live",
        action="store_true",
        help="Fetch live public feeds (FRED, Stooq, Coinbase/CoinGecko, Fed RSS). Default is offline fixture.",
    )
    p.add_argument(
        "--dry-run",
        "--fixture",
        dest="fixture",
        action="store_true",
        help="Use deterministic offline fixture records (default when --live is not set).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        res = capture_golden_snapshot(
            args.snapshot_id,
            snapshots_root=args.snapshots_dir,
            root=args.root,
            live=bool(args.live and not args.fixture),
        )
    except (SchemaValidationError, Pass2FirewallError, AssuranceGateError, ManifestError, RuntimeError) as exc:
        print(f"HARD_ABORT: {exc}", file=sys.stderr)
        return EXIT_HARD_ABORT
    print(
        f"PASS: CAPTURE_PASS1 wrote {res['snapshot_path']} "
        f"(records={res['record_count']}, sha256={res['sha256']}, verified={res['verified_files']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
