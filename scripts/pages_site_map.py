"""Generate ``_site/site_map.json`` for ``build_pages_site.py``.

``pages[]``: ``{title, path, category, description, last_modified, featured, source}`` for every page in the
site. ``category`` maps the template families of ``build_dashboard_manifest.py`` onto the launchpad
categories. ``categories[]`` is the curated block from the committed ``showcase/site_map.json`` (items whose
link is missing from the site are dropped) so ``nav.js`` ``_getMenuConfig()`` keeps working.
"""
from __future__ import annotations

import html
import importlib.util
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pages_site_lib as lib

CATEGORIES = ("Terminals", "Dashboards", "Credit & Risk", "Market Mayhem", "Apps", "Reports", "Archives")
FEATURED = ("index.html", "analyst_os_v5.html", "market_mayhem_dashboard.html", "network_map.html",
            "portal/index.html")
_FAMILY_CATEGORY = {
    "market_mayhem": "Market Mayhem", "newsletter": "Market Mayhem",
    "daily_briefing": "Reports", "market_pulse": "Reports", "house_view": "Reports", "research": "Reports",
    "publications": "Reports", "eval_governance": "Reports",
    "credit": "Credit & Risk", "scenario": "Credit & Risk", "valuation": "Credit & Risk",
    "adam_os": "Terminals", "afos": "Terminals",
    "agents": "Apps", "platform": "Apps",
    "operations": "Dashboards", "markets": "Dashboards", "hub": "Dashboards", "knowledge": "Dashboards",
}
_ARCHIVE_DIR_RE = re.compile(r"(^|/)(archive[^/]*|deprecated_archive|snapshots|ui_archive[^/]*)(/|$)")
_APP_DIR_RE = re.compile(r"(^|/)(apps|portal|widgets|webapp|public)(/|$)")
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)
_H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.I | re.S)
_META_RE = re.compile(r"<meta\s+[^>]*name=[\"']description[\"'][^>]*>", re.I)
_CONTENT_RE = re.compile(r"content=([\"'])(.*?)\1", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")


def _manifest_module():
    path = Path(__file__).resolve().parent / "build_dashboard_manifest.py"
    spec = importlib.util.spec_from_file_location("build_dashboard_manifest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BDM = _manifest_module()


def category(path: str) -> str:
    """Launchpad category for a site path (folder first, then the family/kind of the file name)."""
    parts = path.split("/")
    stem = Path(path).stem.lower()
    folder = "/".join(parts[:-1])
    if _ARCHIVE_DIR_RE.search(folder):
        return "Archives"
    fam = _BDM.family(stem)
    if fam == "other" or (stem == "index" and len(parts) > 1):
        fam = next((f for f in (_BDM.family(p.lower()) for p in reversed(parts[:-1])) if f != "other"), fam)
    if fam in ("market_mayhem", "newsletter"):
        return "Market Mayhem"
    if _BDM.classify(stem) == "terminal" or fam in ("adam_os", "afos"):
        return "Terminals"
    if _APP_DIR_RE.search(folder) and fam not in ("credit", "scenario", "valuation"):
        return "Apps"
    if fam == "hub" and re.search(r"archive|library", stem):
        return "Archives"
    return _FAMILY_CATEGORY.get(fam, "Dashboards")


def _clean(fragment: str, limit: int) -> str:
    text = " ".join(html.unescape(_TAG_RE.sub(" ", fragment)).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


def page_meta(text: str, fallback: str) -> tuple[str, str]:
    title_m, h1_m = _TITLE_RE.search(text), _H1_RE.search(text)
    title = _clean(title_m.group(1), 120) if title_m else ""
    title = title or (_clean(h1_m.group(1), 120) if h1_m else "") or fallback
    desc = ""
    meta = _META_RE.search(text)
    if meta:
        content = _CONTENT_RE.search(meta.group(0))
        desc = _clean(content.group(2), 200) if content else ""
    if not desc and h1_m:
        desc = _clean(h1_m.group(1), 200)
    return title, desc or title


def git_mtimes(repo: Path, pathspecs: list[str]) -> dict[str, int]:
    """Latest commit time per path (one ``git log`` pass; empty when git/history is unavailable)."""
    try:
        out = subprocess.run(["git", "log", "--format=%x00%ct", "--name-only", "--", *pathspecs], cwd=repo,
                             capture_output=True, check=True).stdout.decode("utf-8", "replace")
    except (OSError, subprocess.CalledProcessError):
        return {}
    times: dict[str, int] = {}
    for block in out.split("\0")[1:]:
        lines = block.strip().splitlines()
        if not lines:
            continue
        ts = int(lines[0])
        for name in lines[1:]:
            times.setdefault(name.strip().strip('"'), ts)
    return times


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _curated_categories(repo: Path, out: Path) -> list[dict]:
    src = repo / "showcase" / "site_map.json"
    cats = json.loads(src.read_text(encoding="utf-8")).get("categories", []) if src.exists() else []
    kept = []
    for cat in cats:
        items = [i for i in cat.get("items", []) if lib.is_external(i.get("link", ""))
                 or (out / lib.split_suffix(i.get("link", ""))[0]).is_file()]
        dropped = len(cat.get("items", [])) - len(items)
        if dropped:
            print(f"[site_map] dropped {dropped} curated link(s) missing from the site in '{cat.get('name')}'")
        kept.append({**cat, "items": items})
    return kept


def write(repo: Path, out: Path, harvested: set[str]) -> dict:
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.html"))
    roots = sorted({"showcase"} | {h.split("/")[0] for h in harvested if "/" in h})
    times = git_mtimes(repo, roots + [h for h in harvested if "/" not in h])
    pages = []
    for rel in files:
        is_harvested = rel.startswith(lib.HARVEST_DIR + "/")
        origin = rel[len(lib.HARVEST_DIR) + 1:] if is_harvested else f"showcase/{rel}"
        text = (out / rel).read_text(encoding="utf-8", errors="replace")
        title, desc = page_meta(text, Path(rel).stem.replace("_", " "))
        ts = times.get(origin) or (repo / origin).stat().st_mtime if (repo / origin).exists() else None
        ts = ts or (out / rel).stat().st_mtime
        pages.append({"title": title, "path": rel, "category": category(origin if is_harvested else rel),
                      "description": desc, "last_modified": _iso(ts), "featured": rel in FEATURED,
                      "source": "harvested" if is_harvested else "showcase"})
    by_cat = Counter(p["category"] for p in pages)
    site_map = {
        "schema_version": 2,
        "generated_at": _iso(datetime.now(timezone.utc).timestamp()),
        "base_path": "/adam/",
        "stats": {"total": len(pages), "showcase": sum(p["source"] == "showcase" for p in pages),
                  "harvested": sum(p["source"] == "harvested" for p in pages),
                  "by_category": {c: by_cat.get(c, 0) for c in CATEGORIES}},
        "category_order": list(CATEGORIES),
        "pages": pages,
        "categories": _curated_categories(repo, out),
    }
    (out / "site_map.json").write_text(json.dumps(site_map, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return site_map
