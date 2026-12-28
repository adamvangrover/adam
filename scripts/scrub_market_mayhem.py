#!/usr/bin/env python3
"""Market Mayhem errata scrub, raw-twin archival, and PROV-O annotation pipeline (PR-04).

Never silently alters historical figures: snapshots originals byte-identical to
``archive/raw/market-mayhem/`` with a SHA-256 manifest, then injects idempotent,
transparent ``data-editorial-tag="[ERRATA]"`` callouts, prev/next links, Fortress & Hunt
cross-links, ``state/track_record.jsonl`` checkpoint anchors (preserving
``pre_baseline_gap`` sentinels), and schema.org + W3C PROV-O JSON-LD per edition.

Usage:
    python3 scripts/scrub_market_mayhem.py --snapshot --apply
    python3 scripts/scrub_market_mayhem.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import sys
from html.parser import HTMLParser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ARCHIVE_DIR = REPO_ROOT / "archive" / "raw" / "market-mayhem"
MANIFEST_PATH = RAW_ARCHIVE_DIR / "manifest.sha256.json"
TRACK_RECORD_PATH = REPO_ROOT / "state" / "track_record.jsonl"

MARKER_START = "<!-- ADAM:MM-ERRATA:START -->"
MARKER_END = "<!-- ADAM:MM-ERRATA:END -->"
JSONLD_START = "<!-- ADAM:MM-PROV-JSONLD:START -->"
JSONLD_END = "<!-- ADAM:MM-PROV-JSONLD:END -->"

# Ordered list of active Market Mayhem editions in PR-04's owned lane.
MANAGED_EDITIONS: tuple[str, ...] = (
    "public/market-mayhem/index.html",
    "public/market-mayhem/briefs.html",
    "market-mayhem/dispatches/market_mayhem_vol_iv_no_50_year_end_2026_dispatch.html",
    "market-mayhem/market_mayhem_20260801.html",
    "newsletters/market_mayhem_latest.html",
    "newsletters/market_mayhem_20261107.html",
    "newsletters/market_mayhem_20261031.html",
    "newsletters/market_mayhem_20261027.html",
    "newsletters/market_mayhem_20260829.html",
)

ERRATA_ITEMS: tuple[tuple[str, str, str], ...] = (
    (
        "VVR",
        "[ERRATA]",
        "$2.80 close / $3.17 NAV (-11.67%), target $3.11-$3.14 (replaces prior ~$4.18 / $4.58-$4.62).",
    ),
    (
        "Brent Crude",
        "[ERRATA]",
        "Feb $90.80 / Mar $87.94-$88.22 / FRED Dec 22 $93.05; $95 stop = 4.63% from $90.80.",
    ),
    (
        "HY OAS (BAMLH0A0HYM2)",
        "[ERRATA]",
        "365->355 bps (replaces 371 bps).",
    ),
    (
        "SOFR",
        "[ERRATA]",
        "Nov 30 4.03% / Nov 27 3.98%.",
    ),
    (
        "US 10Y",
        "[ERRATA]",
        "5.04% Treasury/YCharts (FRED DGS10 5.02% lag until Dec 28).",
    ),
    (
        "SPX & MU",
        "[OBSERVED]",
        "SPX 7,430.93 and MU $760.19 confirmed.",
    ),
)


class _AttrCollector(HTMLParser):
    """Stdlib HTML parser extracting data-editorial-tag values and JSON-LD blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.editorial_tags: list[str] = []
        self.jsonld_blocks: list[str] = []
        self._in_jsonld = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        ed = attr_map.get("data-editorial-tag")
        if ed:
            self.editorial_tags.append(ed.strip())
        if tag == "script" and (attr_map.get("type") or "").strip().lower() == "application/ld+json":
            self._in_jsonld = True
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._in_jsonld:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._in_jsonld:
            self.jsonld_blocks.append("".join(self._buf).strip())
            self._in_jsonld = False
            self._buf = []


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _site_rel_for_edition(repo_rel: str) -> str:
    """Map repo-relative path to its deployed /adam/ site-relative path."""
    if repo_rel.startswith("public/market-mayhem/"):
        return repo_rel.removeprefix("public/")
    return repo_rel


def _raw_twin_name(repo_rel: str) -> str:
    return repo_rel.replace("/", "__")


def load_track_record_checkpoints(path: Path = TRACK_RECORD_PATH) -> dict[str, object]:
    """Read state/track_record.jsonl checkpoints while preserving pre_baseline_gap sentinels."""
    checkpoints: list[str] = []
    pre_baseline_gaps: list[dict] = []
    total = 0
    if path.is_file():
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1
            if "pre_baseline_gap" in line or rec.get("pre_baseline_gap") is not None:
                pre_baseline_gaps.append(rec)
            ev = rec.get("event") if isinstance(rec.get("event"), dict) else rec
            fid = ev.get("forecast_id") if isinstance(ev, dict) else None
            if isinstance(fid, str) and fid not in checkpoints and len(checkpoints) < 6:
                checkpoints.append(fid)
    return {
        "total_records": total,
        "checkpoints": checkpoints,
        "pre_baseline_gap_count": len(pre_baseline_gaps),
        "preserve_pre_baseline_gap": True,
    }


def snapshot_originals(repo: Path = REPO_ROOT) -> dict[str, dict[str, object]]:
    """Copy originals byte-identical to archive/raw/market-mayhem/ + SHA-256 manifest."""
    raw_dir = repo / "archive" / "raw" / "market-mayhem"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = raw_dir / "manifest.sha256.json"

    existing: dict[str, dict[str, object]] = {}
    if manifest_file.is_file():
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        existing = data.get("files", {})

    files_map: dict[str, dict[str, object]] = dict(existing)
    for rel in MANAGED_EDITIONS:
        src = repo / rel
        if not src.is_file():
            continue
        twin_name = _raw_twin_name(rel)
        dst = raw_dir / twin_name
        if not dst.is_file():
            shutil.copy2(src, dst)
        files_map[rel] = {
            "source": rel,
            "raw_twin": f"archive/raw/market-mayhem/{twin_name}",
            "sha256": _sha256_file(dst),
            "bytes": dst.stat().st_size,
        }

    manifest = {
        "schema_version": "1.0.0",
        "purpose": "Byte-identical pre-scrub snapshots of Market Mayhem editions (PR-04)",
        "files": dict(sorted(files_map.items())),
    }
    manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest["files"]


def _build_errata_block(
    *,
    repo_rel: str,
    prev_rel: str | None,
    next_rel: str | None,
    raw_info: dict[str, object],
    tr_summary: dict[str, object],
) -> str:
    fh_href = "/adam/fortress-hunt/"
    dir_href = "/adam/directory/"
    prev_html = (
        f'<a href="/adam/{_site_rel_for_edition(prev_rel)}">Prev Edition</a>'
        if prev_rel
        else "<span>First Edition</span>"
    )
    next_html = (
        f'<a href="/adam/{_site_rel_for_edition(next_rel)}">Next Edition</a>'
        if next_rel
        else "<span>Latest Edition</span>"
    )

    rows = "".join(
        f'<li><strong data-editorial-tag="{html.escape(tag, quote=True)}">{html.escape(metric)}</strong>: '
        f"{html.escape(detail)}</li>"
        for metric, tag, detail in ERRATA_ITEMS
    )
    cp_anchors = "".join(
        f'<a id="track-record-{html.escape(re.sub(r"[^A-Za-z0-9._-]", "-", cp), quote=True)}" '
        f'href="{dir_href}" style="margin-right:0.5rem;">{html.escape(cp)}</a>'
        for cp in tr_summary.get("checkpoints", [])
    )
    sha = str(raw_info.get("sha256", ""))
    raw_twin = str(raw_info.get("raw_twin", ""))

    return (
        f"{MARKER_START}\n"
        '<aside class="adam-mm-errata" role="note" aria-label="Market Mayhem Errata and Provenance" '
        'data-editorial-tag="[ERRATA]" '
        f'data-raw-twin="{html.escape(raw_twin, quote=True)}" '
        f'data-raw-sha256="{html.escape(sha, quote=True)}" '
        'style="margin:1rem auto;max-width:1160px;padding:1rem 1.25rem;border:1px solid #C8A24A;'
        'border-left:4px solid #C8A24A;background:#111622;color:#CBD5E1;font-family:ui-monospace,monospace;font-size:0.8rem;">'
        '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:0.5rem;margin-bottom:0.5rem;">'
        '<strong style="color:#F3F5F8;">Market Mayhem Errata &amp; Audit Callout (Original Historical Text Preserved)</strong>'
        f'<span>Raw twin: <code>{html.escape(raw_twin)}</code> (sha256: <code>{html.escape(sha[:16])}</code>)</span>'
        "</div>"
        f'<ul style="margin:0.4rem 0 0.65rem 1.2rem;padding:0;line-height:1.5;">{rows}</ul>'
        '<div style="display:flex;flex-wrap:wrap;gap:0.75rem;align-items:center;border-top:1px solid #263148;padding-top:0.5rem;">'
        f"{prev_html} · {next_html} · "
        f'<a href="{fh_href}">Fortress &amp; Hunt Thesis</a> · '
        f'<a href="{dir_href}">Directory</a>'
        "</div>"
        '<div style="margin-top:0.45rem;font-size:0.72rem;color:#94A3B8;" '
        'data-track-record="state/track_record.jsonl" data-pre-baseline-gap="preserved">'
        f'Track Record Checkpoints ({tr_summary.get("total_records", 0)} records, pre_baseline_gap preserved): '
        f"{cp_anchors or 'none'}"
        "</div>"
        "</aside>\n"
        f"{MARKER_END}"
    )


def _build_jsonld_block(repo_rel: str, raw_info: dict[str, object]) -> str:
    site_rel = _site_rel_for_edition(repo_rel)
    canonical_url = f"https://adamvangrover.github.io/adam/{site_rel}"
    doc = {
        "@context": {"@vocab": "https://schema.org/", "prov": "http://www.w3.org/ns/prov#"},
        "@type": ["Article", "prov:Entity"],
        "@id": canonical_url,
        "name": f"Market Mayhem — {Path(repo_rel).stem}",
        "url": canonical_url,
        "datePublished": "2026-12-24",
        "isPartOf": {"@type": "CreativeWorkSeries", "name": "market-mayhem"},
        "prov:wasGeneratedBy": {"@type": "prov:Activity", "name": "scripts/scrub_market_mayhem.py"},
        "prov:wasDerivedFrom": [
            {
                "@type": "prov:Entity",
                "@id": f"https://adamvangrover.github.io/adam/{raw_info.get('raw_twin', '')}",
                "identifier": str(raw_info.get("sha256", "")),
            }
        ],
        "additionalProperty": [
            {"@type": "PropertyValue", "name": "epistemicTag", "value": "LIVE_OBSERVED"},
            {"@type": "PropertyValue", "name": "editorialTag", "value": "[ERRATA]"},
            {"@type": "PropertyValue", "name": "rawTwinSha256", "value": str(raw_info.get("sha256", ""))},
        ],
    }
    serialized = json.dumps(doc, indent=2, sort_keys=True).replace("</", "<\\/")
    return f'{JSONLD_START}\n<script type="application/ld+json">\n{serialized}\n</script>\n{JSONLD_END}'


def _inject_or_replace(text: str, start: str, end: str, block: str, *, anchor: str) -> str:
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if pattern.search(text):
        return pattern.sub(lambda _: block, text, count=1)
    idx = text.lower().rfind(anchor.lower())
    if idx != -1:
        return text[:idx] + block + "\n" + text[idx:]
    return text + "\n" + block + "\n"


def apply_scrub(repo: Path = REPO_ROOT) -> list[str]:
    """Snapshot originals if needed and apply idempotent errata callouts + PROV-O JSON-LD."""
    manifest_files = snapshot_originals(repo)
    tr_summary = load_track_record_checkpoints(repo / "state" / "track_record.jsonl")
    present = [rel for rel in MANAGED_EDITIONS if (repo / rel).is_file()]
    updated: list[str] = []

    for idx, rel in enumerate(present):
        prev_rel = present[idx - 1] if idx > 0 else None
        next_rel = present[idx + 1] if idx + 1 < len(present) else None
        raw_info = manifest_files[rel]

        path = repo / rel
        content = path.read_text(encoding="utf-8", errors="ignore")
        errata_block = _build_errata_block(
            repo_rel=rel,
            prev_rel=prev_rel,
            next_rel=next_rel,
            raw_info=raw_info,
            tr_summary=tr_summary,
        )
        jsonld_block = _build_jsonld_block(rel, raw_info)

        new_content = _inject_or_replace(content, JSONLD_START, JSONLD_END, jsonld_block, anchor="</head>")
        new_content = _inject_or_replace(new_content, MARKER_START, MARKER_END, errata_block, anchor="</body>")
        if new_content != content:
            path.write_text(new_content, encoding="utf-8")
            updated.append(rel)
    return updated


def verify_scrub(repo: Path = REPO_ROOT) -> list[str]:
    """Verify raw-twin SHA-256 manifest, errata callouts, links, and JSON-LD PROV-O."""
    errors: list[str] = []
    manifest_file = repo / "archive" / "raw" / "market-mayhem" / "manifest.sha256.json"
    if not manifest_file.is_file():
        return [f"Missing raw manifest: {manifest_file}"]

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    files_map = manifest.get("files", {})

    required_tokens = (
        "$2.80 close / $3.17 NAV (-11.67%)",
        "$3.11-$3.14",
        "Feb $90.80 / Mar $87.94-$88.22 / FRED Dec 22 $93.05",
        "$95 stop = 4.63% from $90.80",
        "365-&gt;355 bps",
        "Nov 30 4.03% / Nov 27 3.98%",
        "5.04% Treasury/YCharts (FRED DGS10 5.02% lag until Dec 28)",
        "SPX 7,430.93 and MU $760.19 confirmed",
        "fortress-hunt/",
        "state/track_record.jsonl",
        "pre_baseline_gap",
    )

    for rel in MANAGED_EDITIONS:
        edition = repo / rel
        if not edition.is_file():
            continue
        info = files_map.get(rel)
        if not info:
            errors.append(f"{rel}: missing from archive/raw/market-mayhem/manifest.sha256.json")
            continue
        raw_path = repo / str(info["raw_twin"])
        if not raw_path.is_file():
            errors.append(f"{rel}: raw twin missing at {raw_path}")
        elif _sha256_file(raw_path) != info["sha256"]:
            errors.append(f"{rel}: raw twin SHA-256 mismatch")

        text = edition.read_text(encoding="utf-8", errors="ignore")
        for tok in required_tokens:
            if tok not in text:
                errors.append(f"{rel}: missing required errata/anchor token {tok!r}")

        parser = _AttrCollector()
        parser.feed(text)
        parser.close()
        if "[ERRATA]" not in parser.editorial_tags:
            errors.append(f"{rel}: missing data-editorial-tag='[ERRATA]'")
        if "[OBSERVED]" not in parser.editorial_tags:
            errors.append(f"{rel}: missing data-editorial-tag='[OBSERVED]'")
        if not parser.jsonld_blocks:
            errors.append(f"{rel}: missing application/ld+json PROV-O block")
        else:
            try:
                doc = json.loads(parser.jsonld_blocks[-1])
                if doc.get("@context", {}).get("prov") != "http://www.w3.org/ns/prov#":
                    errors.append(f"{rel}: JSON-LD missing W3C PROV-O context")
            except json.JSONDecodeError as exc:
                errors.append(f"{rel}: invalid JSON-LD ({exc})")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Market Mayhem errata scrub & verifier (PR-04).")
    parser.add_argument("--snapshot", action="store_true", help="Snapshot originals to archive/raw/market-mayhem/")
    parser.add_argument("--apply", action="store_true", help="Apply idempotent errata callouts and JSON-LD PROV-O")
    parser.add_argument("--verify", action="store_true", help="Verify raw snapshots, errata callouts, and PROV-O")
    args = parser.parse_args(argv)

    if args.snapshot:
        files = snapshot_originals(REPO_ROOT)
        print(f"PASS: snapshotted {len(files)} Market Mayhem originals to {RAW_ARCHIVE_DIR}")
    if args.apply:
        updated = apply_scrub(REPO_ROOT)
        print(f"PASS: updated {len(updated)} Market Mayhem editions")
    if args.verify or not (args.snapshot or args.apply):
        errors = verify_scrub(REPO_ROOT)
        if errors:
            for err in errors:
                print(f"FAIL: {err}", file=sys.stderr)
            return 4
        print("PASS: Market Mayhem errata scrub & raw SHA-256 manifest verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
