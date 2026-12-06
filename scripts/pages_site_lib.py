"""Shared helpers for ``build_pages_site.py`` and ``verify_pages_site.py``.

Both scripts parse the same reference patterns (``href``/``src``/``data-root`` attributes, ``fetch()`` string
literals and quoted ``../showcase/`` prefixes) so the verifier checks exactly what the builder normalizes.
"""
from __future__ import annotations

import posixpath
import re

REPO_URL = "https://github.com/adamvangrover/adam"
SITE_DIR = "_site"
HARVEST_DIR = "repo_pages"

ATTR_RE = re.compile(r"""(?<![\w-])(?P<attr>href|src|data-root)\s*=\s*(?P<q>["'])(?P<val>[^"'<>\n]*?)(?P=q)""", re.I)
FETCH_RE = re.compile(r"""\bfetch\(\s*(?P<q>["'`])(?P<val>[^"'`\n]*?)(?P=q)""")
SHOWCASE_PREFIX_RE = re.compile(r"""(?P<q>["'`])(?P<val>(?:\./)?(?:\.\./)+showcase/[^"'`\n]*?)(?P=q)""")
NAV_TAG_RE = re.compile(r"<script\b[^>]*\bsrc\s*=\s*[\"'](?P<src>[^\"']*?(?:^|/)?nav\.js(?:[?#][^\"']*)?)[\"'][^>]*>", re.I)
NAV_SRC_RE = re.compile(r"(?:^|/)nav\.js(?:[?#].*)?$")
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
# Backend routes served by the Flask/FastAPI apps, not static files; reported as warnings, never rewritten.
BACKEND_ROUTE_RE = re.compile(r"^/(?:api|ws|socket\.io|static/api)(?:/|$)")


def is_app_route(path: str) -> bool:
    """Root-relative paths that are server routes (``/api/...`` or extensionless like ``/login``), not files."""
    return bool(BACKEND_ROUTE_RE.match(path)) or (path != "/" and "." not in posixpath.basename(path.rstrip("/")))


def iter_refs(text: str, is_js: bool = False):
    """Yield ``(start, end, kind, value)`` spans for every static local reference in ``text``."""
    seen: set[int] = set()
    patterns = ((FETCH_RE, "fetch"), (SHOWCASE_PREFIX_RE, "literal")) if is_js else (
        (ATTR_RE, None), (FETCH_RE, "fetch"), (SHOWCASE_PREFIX_RE, "literal"))
    for rx, kind in patterns:
        for m in rx.finditer(text):
            if m.start("val") in seen:
                continue
            seen.add(m.start("val"))
            yield m.start("val"), m.end("val"), kind or m.group("attr").lower(), m.group("val")
    if is_js:
        for m in ATTR_RE.finditer(text):
            if m.start("val") not in seen:
                yield m.start("val"), m.end("val"), m.group("attr").lower(), m.group("val")


def static_part(value: str) -> str:
    """The literal prefix of a value (everything before a ``${...}`` interpolation)."""
    return value.split("${", 1)[0]


def is_external(value: str) -> bool:
    v = value.strip()
    return (not v or v.startswith(("#", "//", "?")) or bool(SCHEME_RE.match(v))
            or "{{" in v or "{%" in v or "<%" in v or v.startswith("${"))


def split_suffix(value: str) -> tuple[str, str]:
    """Split ``path?query#frag`` into ``(path, '?query#frag')``."""
    idx = min((i for i in (value.find("?"), value.find("#")) if i >= 0), default=-1)
    return (value, "") if idx < 0 else (value[:idx], value[idx:])


def rel_root(site_rel_file: str) -> str:
    """Relative path from a file in the site to the site root ('.', '..', '../..')."""
    depth = site_rel_file.count("/")
    return "/".join([".."] * depth) or "."


def resolve(base_dir: str, path: str) -> str:
    """Normalize ``path`` relative to ``base_dir`` (both posix, relative to the site/repo root)."""
    return posixpath.normpath(posixpath.join(base_dir, path)) if path else (base_dir or ".")


def escapes(resolved: str) -> bool:
    return resolved == ".." or resolved.startswith("../")


def relpath(target: str, from_dir: str) -> str:
    return posixpath.relpath(target or ".", from_dir or ".")


def js_base_dir(site_rel_file: str) -> str:
    """Document base for paths inside a script: ``js/*.js`` is loaded by top-level pages, others are co-located."""
    d = posixpath.dirname(site_rel_file)
    return "" if d == "js" else d
