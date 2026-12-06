"""Build the self-contained GitHub Pages artifact ``_site/`` (served under ``/adam/``).

1. Copies ``showcase/`` to ``_site/`` and writes ``_site/.nojekyll``.
2. Harvests standalone ``.html`` pages from the rest of the repo into ``_site/repo_pages/<dir>/<file>.html``
   (skipping generated directory listings, Jinja templates, fragments and bundler entry points), copying the
   local assets they reference on demand.
3. Normalizes every ``.html``/``.js`` in ``_site/``: ``../showcase/`` prefixes become depth-relative paths,
   ``nav.js`` tags get ``data-root`` = exact path to the site root, root-relative local paths become relative,
   and references escaping ``_site/`` point to an in-site copy or to the file on GitHub.
4. Writes ``_site/site_map.json`` (``pages[]`` + the curated ``categories[]`` from ``showcase/site_map.json``).

Usage:
    python3 scripts/build_pages_site.py [--out _site] [--verbose]
"""
from __future__ import annotations

import argparse
import posixpath
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pages_site_lib as lib  # noqa: E402
import pages_site_map  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
EXCLUDED_SEGMENTS = {".git", "node_modules", "venv", ".venv", "__pycache__"}
EXCLUDED_PREFIXES = ("_site/", "showcase/", "scripts/templates/", "docs/ui_archive_v1/")
GENERATED_INDEX_MARKERS = ("ADAM AUTO-GENERATED SHOWCASE", "<title>Index of ")
BUNDLER_MARKERS = ("%PUBLIC_URL%", 'src="/src/', ".tsx\"", ".jsx\"")
ASSET_EXTS = {".css", ".js", ".mjs", ".json", ".jsonl", ".csv", ".txt", ".geojson", ".png", ".jpg", ".jpeg",
              ".gif", ".svg", ".webp", ".ico", ".woff", ".woff2", ".ttf", ".otf", ".mp3", ".mp4", ".wav", ".webm",
              ".pdf"}
MAX_ASSET_BYTES = 10 * 1024 * 1024


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="surrogateescape")


def _tracked_html(repo: Path) -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--", "*.html"], cwd=repo, capture_output=True,
                             check=True).stdout.decode("utf-8", "surrogateescape")
        return sorted(p for p in out.split("\0") if p)
    except (OSError, subprocess.CalledProcessError):
        return sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*.html"))


def skip_reason(rel: str, text: str) -> str | None:
    """Why a repo page is not harvested (None = harvest it). Conservative: generated listings are skipped."""
    if set(rel.split("/")[:-1]) & EXCLUDED_SEGMENTS or rel.startswith(EXCLUDED_PREFIXES):
        return "excluded-dir"
    if any(m in text for m in GENERATED_INDEX_MARKERS):
        return "generated-index"
    if "<html" not in text.lower():
        return "fragment"
    if "{%" in text:
        return "jinja-template"
    if any(m in text for m in BUNDLER_MARKERS):
        return "bundler-entry"
    return None


def discover(repo: Path) -> tuple[list[str], dict[str, list[str]]]:
    harvested, skipped = [], {}
    for rel in _tracked_html(repo):
        path = repo / rel
        if not path.is_file():
            continue
        reason = skip_reason(rel, _read(path) if not rel.startswith(EXCLUDED_PREFIXES) else "")
        if reason:
            skipped.setdefault(reason, []).append(rel)
        else:
            harvested.append(rel)
    return harvested, skipped


def site_to_repo_dir(site_dir: str) -> str:
    if site_dir == lib.HARVEST_DIR or site_dir.startswith(lib.HARVEST_DIR + "/"):
        return site_dir[len(lib.HARVEST_DIR) + 1:]
    return posixpath.join("showcase", site_dir) if site_dir else "showcase"


class Normalizer:
    def __init__(self, repo: Path, out: Path) -> None:
        self.repo, self.out = repo, out
        self.stats: Counter = Counter()
        self.unresolved: list[tuple[str, str]] = []
        self.flagged: list[tuple[str, str]] = []
        self.queue: list[str] = []

    def github(self, repo_target: str, suffix: str = "") -> str:
        path = self.repo / repo_target
        while repo_target not in ("", ".") and not path.exists():
            repo_target, path = posixpath.dirname(repo_target), path.parent
            suffix = ""
        if repo_target in ("", "."):
            return lib.REPO_URL
        kind = "tree" if path.is_dir() else "blob"
        return f"{lib.REPO_URL}/{kind}/main/{repo_target}{suffix.split('?')[0] if kind == 'blob' else ''}"

    def locate(self, repo_target: str) -> str | None:
        """Site path for a repo path, copying referenced local assets into ``repo_pages/`` on demand."""
        if repo_target == "showcase" or repo_target.startswith("showcase/"):
            site = repo_target[len("showcase/"):]
            return site if (self.out / site).exists() else None
        if repo_target in ("", "."):
            return None
        site = f"{lib.HARVEST_DIR}/{repo_target}"
        dest, src = self.out / site, self.repo / repo_target
        if dest.is_file():
            return site
        if dest.is_dir():
            return site if (dest / "index.html").is_file() else None
        if (src.is_file() and src.suffix.lower() in ASSET_EXTS and src.stat().st_size <= MAX_ASSET_BYTES
                and not set(repo_target.split("/")) & EXCLUDED_SEGMENTS):
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            self.stats["assets_copied"] += 1
            if dest.suffix in (".js", ".mjs"):
                self.queue.append(site)
            return site
        return None

    def rewrite_ref(self, site_file: str, base: str, kind: str, value: str) -> str | None:
        if kind == "data-root":
            return lib.rel_root(site_file) if lib.escapes(lib.resolve(base, value)) else None
        if lib.is_external(value):
            return None
        sval = lib.static_part(value)
        rest = value[len(sval):]
        path, suffix = lib.split_suffix(sval)
        if not path:
            return None
        if path.startswith("/"):
            return self._root_relative(site_file, base, path, suffix, rest)
        naive = lib.resolve(base, path)
        if naive != "." and not lib.escapes(naive) and (self.out / naive).is_file():
            return None
        repo_target = lib.resolve(site_to_repo_dir(base), path)
        trailing = "/" if path.endswith("/") else ""
        if lib.escapes(repo_target):
            self.unresolved.append((site_file, value))
            return lib.REPO_URL
        site_target = self.locate(repo_target)
        if site_target is not None:
            if site_target == naive:
                return None
            self.stats["paths_rewritten"] += 1
            new = lib.relpath(site_target, base)
            return new + (trailing if not new.endswith("/") else "") + suffix + rest
        if not lib.escapes(naive) and not (self.repo / repo_target).exists():
            self.stats["missing_in_site"] += 1
            return None
        if not (self.repo / repo_target).exists():
            self.unresolved.append((site_file, value))
        self.stats["github_links"] += 1
        return self.github(repo_target, suffix) + (rest if not rest.startswith(("/", "$")) else "")

    def _root_relative(self, site_file: str, base: str, path: str, suffix: str, rest: str) -> str | None:
        if lib.BACKEND_ROUTE_RE.match(path):
            self.flagged.append((site_file, path))
            return None
        self.stats["root_relative_rewritten"] += 1
        if path == "/":
            return lib.relpath("", base) + "/" + suffix + rest
        repo_target = posixpath.normpath(path.lstrip("/"))
        for candidate in (repo_target, "showcase/" + repo_target):
            site_target = self.locate(candidate)
            if site_target is not None:
                trailing = "/" if path.endswith("/") else ""
                return lib.relpath(site_target, base) + trailing + suffix + rest
        if not (self.repo / repo_target).exists():
            if lib.is_app_route(path):
                self.stats["root_relative_rewritten"] -= 1
                self.flagged.append((site_file, path))
                return None
            self.unresolved.append((site_file, path))
        return self.github(repo_target, suffix)

    def _fix_nav_tags(self, site_file: str, text: str) -> str:
        base, root = posixpath.dirname(site_file), lib.rel_root(site_file)

        def fix(m):
            tag, src = m.group(0), m.group("src")
            if not lib.NAV_SRC_RE.search(src):
                return tag
            # Every nav.js tag (including stale co-located copies) loads the canonical site navigator.
            new_src = lib.relpath("js/nav.js", base)
            tag = tag.replace(src, new_src, 1)
            if "data-root" in tag:
                tag = re.sub(r"""data-root\s*=\s*(["'])[^"']*\1""", f'data-root="{root}"', tag)
            else:
                tag = tag[:-1].rstrip() + f' data-root="{root}">'
            self.stats["nav_tags"] += 1
            return tag
        return lib.NAV_TAG_RE.sub(fix, text)

    def process(self, site_file: str) -> None:
        path = self.out / site_file
        text = original = _read(path)
        is_js = path.suffix in (".js", ".mjs")
        base = lib.js_base_dir(site_file) if is_js else posixpath.dirname(site_file)
        if not is_js:
            text = self._fix_nav_tags(site_file, text)
        edits = []
        for start, end, kind, value in lib.iter_refs(text, is_js):
            new = self.rewrite_ref(site_file, base, kind, value)
            if new is not None and new != value:
                edits.append((start, end, new))
        for start, end, new in sorted(edits, reverse=True):
            text = text[:start] + new + text[end:]
        if text != original:
            path.write_text(text, encoding="utf-8", errors="surrogateescape")
            self.stats["files_modified"] += 1


def build(repo: Path, out: Path, verbose: bool = False) -> int:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(repo / "showcase", out, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / ".nojekyll").write_text("", encoding="utf-8")
    harvested, skipped = discover(repo)
    for rel in harvested:
        dest = out / lib.HARVEST_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / rel, dest)
    norm = Normalizer(repo, out)
    norm.queue = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.suffix in (".html", ".js"))
    done: set[str] = set()
    while norm.queue:
        item = norm.queue.pop(0)
        if item not in done:
            done.add(item)
            norm.process(item)
    site_map = pages_site_map.write(repo, out, set(harvested))
    _report(site_map, harvested, skipped, norm, verbose)
    return 0


def _report(site_map: dict, harvested: list[str], skipped: dict, norm: Normalizer, verbose: bool) -> None:
    s = site_map["stats"]
    print(f"[build_pages_site] pages: {s['total']} total = {s['showcase']} showcase + {s['harvested']} harvested")
    print(f"[build_pages_site] categories: {s['by_category']}")
    print(f"[build_pages_site] skipped repo pages: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(skipped.items())))
    print(f"[build_pages_site] rewrites: {dict(sorted(norm.stats.items()))}")
    print(f"[build_pages_site] flagged root-relative server routes (left as-is): {len(norm.flagged)}")
    print(f"[build_pages_site] unresolved links (pointed at GitHub): {len(norm.unresolved)}")
    if verbose:
        for reason, rels in sorted(skipped.items()):
            for rel in rels:
                print(f"  skip[{reason}] {rel}")
        for f, v in norm.flagged:
            print(f"  flag {f}: {v}")
        for f, v in norm.unresolved:
            print(f"  unresolved {f}: {v}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=lib.SITE_DIR, help="output directory relative to the repo root")
    parser.add_argument("--verbose", action="store_true", help="list every skip, flag and unresolved link")
    args = parser.parse_args()
    return build(REPO, REPO / args.out, args.verbose)


if __name__ == "__main__":
    sys.exit(main())
