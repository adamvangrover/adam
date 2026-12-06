#!/usr/bin/env python3
"""Verify the ``_site/`` GitHub Pages artifact produced by ``build_pages_site.py``.

Checks every ``href``/``src``/``data-root``/``fetch()`` reference in ``_site/**/*.html`` and ``_site/js/*.js``:

* FAIL: a relative path that escapes above ``_site/`` (``../`` past the site root);
* FAIL: a root-relative local file path (``/foo.css``) — it breaks under the ``/adam/`` Pages prefix;
* FAIL: ``site_map.json`` missing/invalid, or a ``pages[].path`` / ``categories[].items[].link`` that is not a file;
* WARN: root-relative server routes (``/api/...``, extensionless ``/login``) and in-site links to missing files.

Exit ``0`` when clean, ``1`` on any failure. ``--verbose`` lists every warning.
"""
from __future__ import annotations

import argparse
import json
import posixpath
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pages_site_lib as lib  # noqa: E402

PAGE_KEYS = {"title": str, "path": str, "category": str, "description": str, "last_modified": str, "featured": bool}


def check_refs(site: Path, files: list[Path], errors: list[str], warnings: Counter, details: list[str]) -> int:
    refs = 0
    for path in files:
        rel = path.relative_to(site).as_posix()
        is_js = path.suffix == ".js"
        base = lib.js_base_dir(rel) if is_js else posixpath.dirname(rel)
        text = path.read_text(encoding="utf-8", errors="replace")
        for _start, _end, kind, value in lib.iter_refs(text, is_js):
            if lib.is_external(value):
                continue
            refs += 1
            target, _suffix = lib.split_suffix(lib.static_part(value))
            if not target:
                continue
            if kind == "data-root":
                if lib.escapes(lib.resolve(base, target)):
                    errors.append(f"{rel}: data-root escapes _site/: {value}")
                continue
            if target.startswith("/"):
                if lib.is_app_route(target):
                    warnings["root-relative server route"] += 1
                    details.append(f"{rel}: server route {value}")
                else:
                    errors.append(f"{rel}: root-relative local path: {value}")
                continue
            resolved = lib.resolve(base, target)
            if lib.escapes(resolved):
                errors.append(f"{rel}: escapes _site/: {value}")
            elif "${" not in value and not (site / resolved).exists():
                warnings["in-site link to missing file"] += 1
                details.append(f"{rel}: missing {value}")
    return refs


def check_site_map(site: Path, errors: list[str]) -> dict:
    path = site / "site_map.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"site_map.json invalid: {exc}")
        return {}
    pages = data.get("pages")
    if not isinstance(pages, list) or not pages:
        errors.append("site_map.json: 'pages' must be a non-empty list")
        pages = []
    seen = set()
    for i, page in enumerate(pages):
        bad = [k for k, t in PAGE_KEYS.items() if not isinstance(page.get(k), t)]
        if bad:
            errors.append(f"site_map.json pages[{i}]: missing/invalid {bad}")
            continue
        if page["path"] in seen:
            errors.append(f"site_map.json: duplicate path {page['path']}")
        seen.add(page["path"])
        if lib.escapes(posixpath.normpath(page["path"])) or not (site / page["path"]).is_file():
            errors.append(f"site_map.json: page path not found: {page['path']}")
    cats = data.get("categories")
    if not isinstance(cats, list):
        errors.append("site_map.json: 'categories' (nav.js compatibility block) must be a list")
        cats = []
    for cat in cats:
        for item in cat.get("items", []):
            if lib.is_external(item.get("link", "")):
                continue
            link = lib.split_suffix(item.get("link", ""))[0]
            if not item.get("name") or not link or not (site / link).is_file():
                errors.append(f"site_map.json: categories item not found: {item.get('name')} -> {item.get('link')}")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--site", default=lib.SITE_DIR, help="site directory (default: _site)")
    parser.add_argument("--verbose", action="store_true", help="list every warning")
    args = parser.parse_args()
    site = Path(args.site).resolve()
    if not site.is_dir():
        print(f"[verify_pages_site] FAIL: {site} does not exist (run scripts/build_pages_site.py)")
        return 1
    errors: list[str] = []
    warnings: Counter = Counter()
    details: list[str] = []
    html_files = sorted(site.rglob("*.html"))
    js_files = sorted((site / "js").glob("*.js"))
    for required in ("index.html", ".nojekyll", "js/nav.js", "site_map.json"):
        if not (site / required).exists():
            errors.append(f"missing required file: {required}")
    refs = check_refs(site, html_files + js_files, errors, warnings, details)
    data = check_site_map(site, errors)
    stats = data.get("stats", {})
    print(f"[verify_pages_site] scanned {len(html_files)} html + {len(js_files)} js files, {refs} local references")
    print(f"[verify_pages_site] site_map.json: {len(data.get('pages', []))} pages "
          f"({stats.get('showcase', '?')} showcase + {stats.get('harvested', '?')} harvested), "
          f"{len(data.get('categories', []))} nav categories")
    for name, count in sorted(warnings.items()):
        print(f"[verify_pages_site] WARN {name}: {count}")
    if args.verbose:
        for line in details:
            print(f"  warn {line}")
    if errors:
        print(f"[verify_pages_site] FAIL: {len(errors)} error(s)")
        for line in errors[:200]:
            print(f"  error {line}")
        return 1
    print("[verify_pages_site] PASS: no escaping paths, no root-relative local paths, site_map.json valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
