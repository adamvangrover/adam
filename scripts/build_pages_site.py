#!/usr/bin/env python3
"""Assemble the GitHub Pages artifact so the repo-root launchpad (``index.html``) is the site root.

Python stdlib only (no Node/pnpm). Layout of ``<out>`` (default ``_site/``):

* every file of ``showcase/`` at the site root, so the URLs published before this script keep working;
* root ``index.html`` (launchpad) replaces ``showcase/index.html`` at ``/``; the gallery stays at ``/showcase/``;
* ``showcase/``, ``public/``, the Market Mayhem kit and ``exports/market_mayhem/`` (the reports the standalone
  issue links to) copied under their repo paths;
* every other existing local file the launchpad or ``index_v30_1.html`` links to, at its repo path.

    python scripts/build_pages_site.py            # writes _site/
    python scripts/build_pages_site.py --out DIR

Exit codes: 0 PASS, 2 HOLD (kill latch set), 4 FAIL (a launchpad link does not resolve inside the site).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT_PAGES = ("index.html", "index_v30_1.html")
TREES = ("showcase", "public", "reports/market_mayhem/2026-11-25", "exports/market_mayhem")
HOLD, FAIL = 2, 4


def local_links(html: str) -> set[str]:
    """Repo-relative paths a root page serves from the site (GitHub-source links are excluded)."""
    links = {m.group(1) for m in re.finditer(r'path: "([^"]+)", live: true', html)}
    links |= {e["u"] for block in re.findall(r"const omniIndex = (\[.*?\]);", html, re.S) for e in json.loads(block)}
    links |= {h for h in re.findall(r'(?:href|src)="([^"#?]+)', html) if ":" not in h and "$" not in h}
    gate = re.search(r"const KIT_GATE = \{(.*?)\};", html, re.S)
    if gate:
        links |= set(re.findall(r'prov: "([^"]+)"', gate.group(1)))
    out = set()
    for link in links:
        link = link.removeprefix("./")
        if link and not link.startswith(("/", "#")) and ".." not in Path(link).parts:
            out.add(link)
    return out


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def build(repo: Path, out: Path) -> list[str]:
    """Write the site and return the launchpad links that do not resolve inside it."""
    out_r, repo_r = out.resolve(), repo.resolve()
    if out_r == repo_r or out_r in repo_r.parents or (repo_r in out_r.parents and out_r != repo_r / "_site"):
        raise ValueError(f"refusing to replace {out}: inside the repo the output must be _site/")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(repo / "showcase", out)
    for tree in TREES:
        shutil.copytree(repo / tree, out / tree, dirs_exist_ok=True)
    for page in ROOT_PAGES:
        _copy_file(repo / page, out / page)
    for page in ROOT_PAGES:
        for link in sorted(local_links((repo / page).read_text(encoding="utf-8"))):
            src = repo / link
            if src.is_file() and not (out / link).exists():
                _copy_file(src, out / link)
    launchpad = local_links((repo / "index.html").read_text(encoding="utf-8"))
    return sorted(link for link in launchpad if not (out / link).exists())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "_site")
    args = parser.parse_args(argv)
    if Path(os.environ.get("ADAM_HALT_FILE") or REPO_ROOT / ".adam_halt").exists():
        print("HOLD: kill latch set", file=sys.stderr)
        return HOLD
    try:
        missing = build(REPO_ROOT, args.out)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return FAIL
    if missing:
        print("FAIL: launchpad links missing from the site: " + ", ".join(missing), file=sys.stderr)
        return FAIL
    print(f"PASS: site assembled in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
