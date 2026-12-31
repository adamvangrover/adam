#!/usr/bin/env python3
"""Assemble the unified GitHub Pages site into ``_site/`` (or ``--out DIR``) for ``/adam/`` deployment.

Combines the unified ADAM OS pipeline (React Analytical OS build, cartridge-rendered
dossiers, launchpad template, ``site_map.json``, ``eval_traces.json``, and subpath
rewriting) with fail-closed build guardrails:

- kill-latch enforcement via ``ADAM_HALT_FILE`` or ``.adam_halt``;
- ``--out`` destination confinement prior to destructive cleanup;
- ``/adam/`` path-escape rewriting plus target-existence verification across core HTML
  surfaces and ``site_map.json``;
- optional legacy URL support (``--legacy-showcase-root`` and ``index_v30_1.html`` /
  legacy report trees if present in the repository).

Usage:
    python scripts/build_pages_site.py
    python scripts/build_pages_site.py --out _site --skip-npm
    python scripts/build_pages_site.py --legacy-showcase-root

Exit codes:
    0 PASS  Site assembled and verified.
    2 HOLD  Kill latch is set; build aborted without modifying output.
    4 FAIL  Build, path-confinement, or link-verification check failed.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = "/adam/"
SITE_ORIGIN = "https://adamvangrover.github.io"
SITE_MAP_SCHEMA_VERSION = "2.0.0"

CANONICAL_EPISTEMIC_TAGS = ("LIVE_OBSERVED", "STRESS_SIM_TAIL", "FEED_REQ", "API_HYDRATE")
EDITORIAL_TAGS = (
    "[REFRESHED]",
    "[REWRITTEN]",
    "[ERRATA]",
    "[ARCHIVED]",
    "[STALE-DATA]",
    "[CONNECTED]",
    "[OBSERVED]",
    "[CALCULATED]",
    "[MODEL EST.]",
    "[PENDING]",
    "[REJECTED]",
)

PASS, HOLD, FAIL = 0, 2, 4

COPY_DIRS = [
    ("assets", "assets"),
    ("shared/ui", "shared/ui"),
    ("directory", "directory"),
    ("catalog", "catalog"),
    ("public", "public"),
    ("newsletters", "newsletters"),
    ("briefings", "briefings"),
    ("exports/market_mayhem", "exports/market_mayhem"),
    ("reports/market_mayhem/2026-11-25", "reports/market_mayhem/2026-11-25"),
    ("market-mayhem", "market-mayhem"),
    ("data/terminal", "data/terminal"),
]

COPY_IGNORE = shutil.ignore_patterns(".git", "node_modules", "__pycache__")

LINK_ATTR_RE = re.compile(r"""(?P<attr>\b(?:href|src))=(?P<q>["'])(?P<url>[^"']+)(?P=q)""")
IGNORED_SCHEMES = ("http://", "https://", "//", "mailto:", "data:", "javascript:", "#", "tel:")


def _check_kill_latch(repo: Path) -> Path | None:
    """Return the active kill-latch path if present, else None."""
    env_halt = os.environ.get("ADAM_HALT_FILE", "").strip()
    halt_path = Path(env_halt) if env_halt else (repo / ".adam_halt")
    return halt_path if halt_path.exists() else None


def _validate_out_dir(repo: Path, out: Path) -> Path:
    """Ensure ``out`` is safe to delete and recreate."""
    out_r = out.resolve()
    repo_r = repo.resolve()
    default_site = (repo_r / "_site").resolve()

    if out_r == out_r.parent:
        raise ValueError(f"refusing to replace filesystem root: {out}")
    if out_r == repo_r or repo_r.is_relative_to(out_r):
        raise ValueError(f"refusing to replace {out}: target overlaps repository root")
    if out_r.is_relative_to(repo_r) and out_r != default_site:
        raise ValueError(f"refusing to replace {out}: inside the repo the output must be _site/")
    return out_r


def _resolve_in_root(root: Path, rel_path: str) -> Path | None:
    """Confine a relative path strictly inside ``root``; return None on traversal or escape."""
    cleaned = unquote(rel_path).removeprefix("./")
    if not cleaned or "\x00" in cleaned or cleaned.startswith(("/", "\\")):
        return None
    parts = Path(cleaned).parts
    if ".." in parts:
        return None
    root_r = root.resolve()
    candidate = (root_r / cleaned).resolve()
    if not candidate.is_relative_to(root_r):
        return None
    return candidate


def _exists_in_site(out: Path, rel_posix: str) -> bool:
    """Check that a site-relative POSIX path resolves to a file or directory index inside ``out``."""
    cleaned = unquote(rel_posix).strip("/")
    out_r = out.resolve()
    if not cleaned or cleaned == ".":
        return (out_r / "index.html").is_file()
    if "\x00" in cleaned or ".." in Path(cleaned).parts:
        return False
    target = (out_r / cleaned).resolve()
    if not target.is_relative_to(out_r):
        return False
    return target.is_file() or (target.is_dir() and (target / "index.html").is_file())


def local_links(html_text: str) -> set[str]:
    """Extract repo/site-relative local paths referenced in a root HTML surface."""
    links: set[str] = {m.group(1) for m in re.finditer(r'path:\s*"([^"]+)",\s*live:\s*true', html_text)}
    for block in re.findall(r"const omniIndex = (\[.*?\]);", html_text, re.S):
        try:
            entries = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and isinstance(entry.get("u"), str):
                    links.add(entry["u"])
    links |= {
        h
        for h in re.findall(r'(?:href|src)=["\']([^"\'#?]+)["\']', html_text)
        if not h.startswith(IGNORED_SCHEMES) and ":" not in h and "$" not in h and "{" not in h and "}" not in h
    }
    gate = re.search(r"const KIT_GATE = \{(.*?)\};", html_text, re.S)
    if gate:
        links |= set(re.findall(r'prov:\s*"([^"]+)"', gate.group(1)))

    out: set[str] = set()
    for link in links:
        link = link.removeprefix("./").strip()
        if not link or link.startswith(("/", "#")) or "\x00" in link:
            continue
        if ".." in Path(unquote(link)).parts:
            continue
        out.add(link)
    return out


def _badge_html(tag: str) -> str:
    cls = "adam-badge-live" if tag == "LIVE_OBSERVED" else ("adam-badge-sim" if tag == "STRESS_SIM_TAIL" else "adam-badge-feed")
    label = "LIVE" if tag == "LIVE_OBSERVED" else ("SIM TAIL" if tag == "STRESS_SIM_TAIL" else tag)
    return f'<span class="adam-badge {cls}">{html.escape(label)}</span>'


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=COPY_IGNORE)


def _copy_legacy_showcase_root(repo: Path, out: Path) -> None:
    """Copy non-index files from ``showcase/`` to site root so legacy flat URLs remain valid."""
    showcase_dir = repo / "showcase"
    if not showcase_dir.is_dir():
        return
    for item in showcase_dir.iterdir():
        if item.name in {"index.html", ".git", "node_modules", "__pycache__"}:
            continue
        dst = out / item.name
        if item.is_dir():
            _copy_tree(item, dst)
        elif item.is_file():
            _copy_file(item, dst)


def _find_npm() -> str | None:
    npm_bin = shutil.which("npm")
    if npm_bin:
        return npm_bin
    nvm = sorted((Path.home() / ".nvm" / "versions" / "node").glob("*/bin/npm"), reverse=True)
    return str(nvm[0]) if nvm else None


def _source_epoch(deterministic: bool) -> int | None:
    if not deterministic:
        return None
    raw = os.environ.get("SOURCE_DATE_EPOCH", "1765411200")
    return int(raw)


def compute_site_hash(site_dir: Path) -> str:
    """Compute a deterministic SHA-256 over every file path and byte content in ``site_dir``."""
    import hashlib

    h = hashlib.sha256()
    for p in sorted(site_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(site_dir).as_posix()
            h.update(rel.encode("utf-8") + b"\0")
            h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


def _normalize_deterministic_tree(out: Path, epoch: int) -> None:
    text_exts = {".html", ".htm", ".css", ".js", ".json", ".svg", ".txt", ".xml", ".md", ".yaml", ".yml"}
    for p in sorted(out.rglob("*")):
        if p.is_file():
            if p.suffix.lower() in text_exts:
                raw = p.read_bytes()
                if b"\r\n" in raw:
                    p.write_bytes(raw.replace(b"\r\n", b"\n"))
            os.utime(p, (epoch, epoch))


def build_react_app(repo: Path, out: Path, *, skip_npm: bool) -> None:
    react_dir = repo / "analytical-os-template"
    if not skip_npm:
        npm_bin = _find_npm()
        if not npm_bin:
            raise RuntimeError("npm not found on PATH; pass --skip-npm if dist/ is prebuilt.")
        env = os.environ.copy()
        env["PATH"] = f"{Path(npm_bin).parent}{os.pathsep}{env.get('PATH', '')}"
        subprocess.run([npm_bin, "ci", "--no-audit", "--no-fund"], cwd=react_dir, env=env, check=True)
        subprocess.run([npm_bin, "run", "build"], cwd=react_dir, env=env, check=True)
    dist_dir = react_dir / "dist"
    if not dist_dir.is_dir():
        raise RuntimeError(f"Expected built React output at {dist_dir}")
    _copy_tree(dist_dir, out / "analytical-os")


def _find_node() -> str | None:
    node_bin = shutil.which("node")
    if node_bin:
        return node_bin
    nvm = sorted((Path.home() / ".nvm" / "versions" / "node").glob("*/bin/node"), reverse=True)
    return str(nvm[0]) if nvm else None


def build_workstation_suite(repo: Path, out: Path, *, deterministic: bool = False) -> None:
    """Compile the AFOS Universal Standalone Workstation Suite into ``out/workstation/``."""
    builder = repo / "workstation" / "scripts" / "build_workstation.mjs"
    if not builder.is_file():
        return
    node_bin = _find_node()
    if not node_bin:
        raise RuntimeError("node not found on PATH; required to compile workstation/ suite.")
    cmd = [node_bin, str(builder), "--out", str(out / "workstation")]
    if deterministic:
        cmd.append("--deterministic")
    subprocess.run(cmd, cwd=repo, check=True)


def render_dossiers(repo: Path, out: Path, cartridge: dict) -> list[dict]:
    template_path = repo / "scripts" / "templates" / "dossier.html"
    tmpl = template_path.read_text(encoding="utf-8")
    out_dir = out / "dossiers"
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict] = []
    jsonlogic_ver = cartridge.get("meta", {}).get("jsonLogicVersion", "pdil_v30.next")

    for d in cartridge.get("dossiers", []):
        slug = d["slug"]
        if not re.fullmatch(r"[A-Za-z0-9._-]+", slug):
            raise ValueError(f"Unsafe dossier slug: {slug!r}")
        bluf_items = "".join(f"<li>{html.escape(line)}</li>" for line in d.get("bluf", []))
        pulse_rows = "".join(
            f"<tr><td><strong>{html.escape(r['instrument'])}</strong></td>"
            f"<td>{html.escape(r['level'])}</td>"
            f"<td>{html.escape(r.get('change', ''))}</td>"
            f"<td>{html.escape(r.get('signal', ''))}</td>"
            f"<td>{_badge_html(r['epistemic'])}</td></tr>"
            for r in d.get("marketPulse", [])
        )
        dive_cards = "".join(
            f'<article class="adam-panel dive-card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;">'
            f'<strong>{html.escape(x["ticker"])} — {html.escape(x["company"])}</strong>'
            f'{_badge_html(x["epistemic"])}</div>'
            f'<div class="kicker" style="margin:0.35rem 0;">{html.escape(x["side"])} · '
            f'Conviction {int(round(x["conviction"] * 100))}% · 12M PT: {_badge_html(x["consensus12mPt"])}</div>'
            f'<p style="margin:0.35rem 0;font-size:0.88rem;">{html.escape(x["thesis"])}</p>'
            f'<div class="kicker">Catalyst: {html.escape(x["catalyst"])}</div>'
            f"</article>"
            for x in d.get("longShortDeepDives", [])
        )
        fx_rows = "".join(
            f"<tr><td><strong>{html.escape(r['market'])}</strong></td>"
            f"<td>{html.escape(r['metric'])}</td>"
            f"<td>{html.escape(r['regime'])}</td>"
            f"<td>{_badge_html(r['epistemic'])}</td></tr>"
            for r in d.get("sovereignFxTape", [])
        )
        regime = d.get("macroRegime", {})
        replacements = {
            "{{TITLE}}": html.escape(d["title"]),
            "{{SUBTITLE}}": html.escape(d.get("subtitle", "")),
            "{{ISSUE_NUMBER}}": html.escape(d.get("issueNumber", "")),
            "{{DATE}}": html.escape(d.get("date", "")),
            "{{AUTHOR}}": html.escape(d.get("author", "")),
            "{{EPISTEMIC}}": html.escape(d.get("epistemic", "LIVE_OBSERVED")),
            "{{JSONLOGIC_VERSION}}": html.escape(jsonlogic_ver),
            "{{BLUF_ITEMS}}": bluf_items,
            "{{REGIME_LABEL}}": html.escape(regime.get("regimeLabel", "")),
            "{{GLITCH_TITLE}}": html.escape(regime.get("glitchTitle", "")),
            "{{REGIME_ANALYSIS}}": html.escape(regime.get("analysis", "")),
            "{{STRESS_TAIL_NOTE}}": html.escape(regime.get("stressTailNote", "")),
            "{{MARKET_PULSE_ROWS}}": pulse_rows,
            "{{DEEP_DIVE_CARDS}}": dive_cards,
            "{{SOVEREIGN_FX_ROWS}}": fx_rows,
        }
        page = tmpl
        for k, v in replacements.items():
            page = page.replace(k, v)
        out_path = out_dir / f"{slug}.html"
        out_path.write_text(page, encoding="utf-8")
        rendered.append({"title": d["title"], "path": f"dossiers/{slug}.html", "slug": slug})
    return rendered


def _build_live_tape_html(repo: Path) -> str:
    macro_path = repo / "data" / "market_snapshots" / "macro_latest.json"
    if not macro_path.is_file():
        return "<span><strong>ADAM OS</strong> v30.2 Deterministic PDIL Engine [LIVE_OBSERVED]</span>"
    try:
        ms = json.loads(macro_path.read_text(encoding="utf-8")).get("series", {})
    except Exception:
        return "<span><strong>ADAM OS</strong> v30.2 Deterministic PDIL Engine [LIVE_OBSERVED]</span>"
    specs = [
        ("US 10Y", "DGS10", "%", 1.0, 2),
        ("SOFR", "SOFR", "%", 1.0, 2),
        ("US 2Y", "DGS2", "%", 1.0, 2),
        ("IG OAS", "BAMLC0A0CM", " bps", 100.0, 0),
        ("BB OAS", "BAMLH0A1HYBB", " bps", 100.0, 0),
        ("HY OAS", "BAMLH0A0HYM2", " bps", 100.0, 0),
        ("CCC OAS", "BAMLH0A3HYC", " bps", 100.0, 0),
        ("VIX", "VIXCLS", "", 1.0, 2),
    ]
    spans = []
    for lbl, sid, unit, scale, digits in specs:
        val = ms.get(sid, {}).get("value")
        if val is None:
            continue
        obs = ms.get(sid, {}).get("observation_date", "")
        spans.append(
            f"<span><strong>{html.escape(lbl)}</strong> {float(val) * scale:.{digits}f}{html.escape(unit)} "
            f"<em style=\"color:var(--adam-accent)\">[OBSERVED {html.escape(obs)}]</em></span>"
        )
    spans.append("<span><strong>COVERAGE</strong> 60 Issuers (IG 34 · BB 8 · B 7 · CCC 11) [PDIL v30.2]</span>")
    return "".join(spans + spans)


def render_launchpad(repo: Path, out: Path, *, epoch: int | None = None) -> None:
    tmpl = (repo / "scripts" / "templates" / "launchpad.html").read_text(encoding="utf-8")
    dt = datetime.fromtimestamp(epoch, tz=timezone.utc) if epoch is not None else datetime.now(timezone.utc)
    now = dt.strftime("%Y-%m-%d")
    rendered = tmpl.replace("{{BUILD_DATE}}", now).replace("{{LIVE_TAPE_HTML}}", _build_live_tape_html(repo))
    (out / "index.html").write_text(rendered, encoding="utf-8")


def render_media_gallery(repo: Path, out: Path, *, epoch: int | None = None) -> None:
    """Render the ADAM OS Media & Visual Asset Vault at ``_site/media/index.html``."""
    manifest_path = repo / "assets" / "media" / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    items = manifest.get("items") or []
    cards: list[str] = []
    for it in items:
        rel = str(it.get("path", "")).lstrip("/")
        if not rel:
            continue
        title = html.escape(str(it.get("title") or it.get("slug") or rel))
        kind = html.escape(str(it.get("kind", "asset")))
        fmt = html.escape(str(it.get("format", "")).upper())
        use = html.escape(str(it.get("recommended_use", "")))
        ed_tag = html.escape(str(it.get("editorial_tag", "[OBSERVED]")))
        sha_short = html.escape(str(it.get("sha256", ""))[:16])
        size_kb = max(1, int(it.get("bytes", 0)) // 1024)
        dims = f"{it['width']}×{it['height']}" if it.get("width") and it.get("height") else "Vector SVG"
        rel_src = html.escape(f"../{rel}")
        pub_url = html.escape(f"{BASE_PATH}{rel}")
        md_snip = html.escape(f"![{it.get('title', rel)}]({rel})", quote=True)
        html_snip = html.escape(
            f'<figure data-editorial-tag="{it.get("editorial_tag", "[OBSERVED]")}"><img src="{BASE_PATH}{rel}" alt="{it.get("title", rel)}" loading="lazy" /></figure>',
            quote=True,
        )
        cards.append(
            f'<article class="adam-panel" style="display:flex;flex-direction:column;gap:0.65rem;padding:0.9rem;" '
            f'data-afos-tag="LIVE_OBSERVED" data-editorial-tag="{ed_tag}">'
            f'<div style="aspect-ratio:16/9;overflow:hidden;border-radius:6px;border:1px solid var(--adam-border);'
            f'background:var(--adam-surface-2, #111622);display:flex;align-items:center;justify-content:center;">'
            f'<img src="{rel_src}" alt="{title}" loading="lazy" style="width:100%;height:100%;object-fit:contain;" />'
            f'</div>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap;">'
            f'<strong style="font-size:0.95rem;">{title}</strong>'
            f'<span class="adam-mono" style="font-size:0.7rem;color:var(--adam-accent-gold);">{fmt} · {dims} · {size_kb} KB</span>'
            f'</div>'
            f'<p style="margin:0;font-size:0.82rem;color:var(--adam-text-muted);">{use}</p>'
            f'<div class="adam-mono" style="font-size:0.7rem;color:var(--adam-text-muted);">{kind} · sha256:{sha_short} · {ed_tag}</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:0.4rem;margin-top:auto;">'
            f'<button type="button" class="adam-btn" data-copy="{pub_url}">Copy URL</button>'
            f'<button type="button" class="adam-btn" data-copy="{md_snip}">Copy MD</button>'
            f'<button type="button" class="adam-btn" data-copy="{html_snip}">Copy HTML</button>'
            f'<a class="adam-btn" href="{rel_src}" target="_blank" rel="noopener">Open Raw ↗</a>'
            f'</div></article>'
        )

    media_dir = out / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    gallery_html = (
        '<!DOCTYPE html>\n<html lang="en" data-theme="obsidian">\n<head>\n'
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        '  <title>ADAM OS // Media &amp; Visual Asset Vault</title>\n'
        f'  <meta property="og:title" content="ADAM OS // Media &amp; Visual Asset Vault" />\n'
        f'  <meta property="og:image" content="{SITE_ORIGIN}{BASE_PATH}assets/media/editorial/og-adam-os.png" />\n'
        '  <link rel="icon" type="image/svg+xml" href="../assets/media/svg/favicon.svg" />\n'
        '  <link rel="stylesheet" href="../shared/ui/adam_tokens.css" />\n'
        '  <link rel="stylesheet" href="../shared/ui/adam_print.css" media="print" />\n'
        '  <script src="../shared/ui/adam_shell.js" defer></script>\n'
        '</head>\n<body>\n'
        '  <a class="adam-skip-link" href="#main-content">Skip to media gallery</a>\n'
        '  <div id="adam-shell-mount"></div>\n'
        '  <main id="main-content" class="adam-container" style="padding-top:1.25rem;padding-bottom:2.5rem;">\n'
        '    <p class="adam-mono" style="margin:0;font-size:0.75rem;color:var(--adam-accent-gold);">'
        '<a href="../index.html">← Launchpad</a> &nbsp;·&nbsp; <a href="../publications.html">Publications Newsroom</a> &nbsp;·&nbsp; '
        '<a href="../assets/media/manifest.json">manifest.json</a></p>\n'
        '    <h1 style="margin:0.35rem 0 0.45rem;font-size:1.7rem;">Media &amp; Visual Asset Vault</h1>\n'
        f'    <p style="margin:0 0 1.2rem;max-width:82ch;color:var(--adam-text-muted);">Canonical editorial covers, theme-aware SVGs, brand marks, and OpenGraph cards ({len(cards)} sealed assets). Drop new visuals via <code>python3 scripts/ingest_dropin.py --cadence weekly &lt;image&gt;</code>.</p>\n'
        '    <section style="display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:1rem;">\n'
        + "\n".join(cards)
        + '\n    </section>\n'
        '  </main>\n'
        '  <script>\n'
        '    document.querySelectorAll("[data-copy]").forEach(function (btn) {\n'
        '      btn.addEventListener("click", function () {\n'
        '        var val = btn.getAttribute("data-copy") || "";\n'
        '        if (navigator.clipboard && navigator.clipboard.writeText) {\n'
        '          navigator.clipboard.writeText(val).then(function () {\n'
        '            var orig = btn.textContent; btn.textContent = "Copied!";\n'
        '            setTimeout(function () { btn.textContent = orig; }, 1400);\n'
        '          });\n'
        '        }\n'
        '      });\n'
        '    });\n'
        '  </script>\n'
        '</body>\n</html>\n'
    )
    (media_dir / "index.html").write_text(gallery_html, encoding="utf-8")


def _copy_legacy_secondary_page(repo: Path, out: Path, filename: str = "index_v30_1.html") -> bool:
    """Copy a legacy secondary root HTML page and its existing local assets if present."""
    src_page = repo / filename
    if not src_page.is_file():
        return False
    _copy_file(src_page, out / filename)
    for link in sorted(local_links(src_page.read_text(encoding="utf-8", errors="ignore"))):
        src = _resolve_in_root(repo, link)
        dst = _resolve_in_root(out, link)
        if src and dst and src.is_file() and not dst.exists():
            _copy_file(src, dst)
    return True


def _extract_title(html_file: Path, fallback: str) -> str:
    try:
        head = html_file.read_text(encoding="utf-8", errors="ignore")[:4096]
        m = re.search(r"<title>(.*?)</title>", head, re.IGNORECASE | re.DOTALL)
        if m:
            cleaned = re.sub(r"\s+", " ", m.group(1)).strip()
            if cleaned:
                return cleaned
    except OSError:
        pass
    return fallback


class _EditorialTagParser(HTMLParser):
    """Stdlib HTML parser extracting the first ``data-editorial-tag`` attribute and local links."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.editorial_tag: str | None = None
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, val in attrs:
            if not val:
                continue
            if name == "data-editorial-tag" and self.editorial_tag is None:
                cleaned = val.strip()
                if cleaned:
                    self.editorial_tag = cleaned
            elif name == "href" and tag == "a":
                self.hrefs.append(val.strip())


def _inspect_html_surface(html_file: Path) -> tuple[str | None, list[str]]:
    """Return ``(editorial_tag, local_a_hrefs)`` parsed via stdlib ``HTMLParser``."""
    parser = _EditorialTagParser()
    try:
        parser.feed(html_file.read_text(encoding="utf-8", errors="ignore"))
        parser.close()
    except (OSError, ValueError):
        return None, []
    return parser.editorial_tag, parser.hrefs


def _infer_series(path: str, category: str) -> str:
    """Map a site-relative path/category to a stable machine series slug."""
    norm = path.lstrip("./")
    prefix = norm.split("/", 1)[0]
    known = {
        "market-mayhem": "market-mayhem",
        "fortress-hunt": "fortress-hunt",
        "outlook-2027": "outlook-2027",
        "dossiers": "dossiers",
        "newsletters": "newsletters",
        "briefings": "briefings",
        "showcase": "showcase",
        "analytical-os": "analytical-os",
        "exports": "market-mayhem",
        "data": "terminals",
        "ide": "studio",
        "navigator": "gateway",
        "directory": "gateway",
        "catalog": "gateway",
        "workstation": "workstation",
        "tutorials": "tutorials",
        "publications": "publications",
    }
    if prefix in known:
        return known[prefix]
    if norm in {"index.html", "index_v30_1.html"}:
        return "gateway"
    if norm == "adam_os_v31_1_portal.html":
        return "terminals"
    return re.sub(r"[^a-z0-9]+", "-", category.lower()).strip("-") or "general"


def _infer_status(path: str, category: str, editorial_tag: str | None) -> str:
    """Infer publication lifecycle status without mutating canonical epistemic tags."""
    if editorial_tag == "[ARCHIVED]" or "archive/" in path:
        return "archived"
    if editorial_tag == "[STALE-DATA]":
        return "stale"
    if editorial_tag == "[ERRATA]":
        return "errata"
    if category.lower() == "legacy" or path == "index_v30_1.html":
        return "legacy"
    return "active"


def _normalize_inbound_target(out: Path, src_file: Path, raw_href: str) -> str | None:
    """Resolve an HTML ``href`` relative to ``src_file`` into a site-relative POSIX path."""
    if not raw_href or raw_href.startswith(IGNORED_SCHEMES) or "$" in raw_href or "{" in raw_href:
        return None
    clean = raw_href.split("#", 1)[0].split("?", 1)[0].strip()
    if not clean:
        return None
    if clean.startswith(BASE_PATH):
        rel = clean.removeprefix(BASE_PATH).lstrip("/")
    elif clean.startswith("/"):
        rel = clean.lstrip("/")
    else:
        src_dir = src_file.parent.relative_to(out).as_posix()
        rel = posixpath.normpath(posixpath.join("" if src_dir == "." else src_dir, clean))
    if not rel or rel == "." or rel == ".." or rel.startswith("../"):
        return None
    return rel


def emit_jsonld_prov(
    *,
    title: str,
    path: str,
    date_published: str,
    description: str = "",
    series: str = "adam-os",
    epistemic_tag: str = "LIVE_OBSERVED",
    editorial_tag: str | None = None,
    jsonlogic_version: str = "pdil_v30.next",
    was_derived_from: list[str] | None = None,
    source_sha256: str | None = None,
    as_script_tag: bool = False,
) -> dict | str:
    """Pure helper emitting schema.org + W3C PROV-O JSON-LD metadata for a static ADAM surface."""
    if epistemic_tag not in CANONICAL_EPISTEMIC_TAGS:
        raise ValueError(f"Unsupported epistemic_tag {epistemic_tag!r}; expected one of {CANONICAL_EPISTEMIC_TAGS}")
    clean_path = unquote(path).lstrip("/")
    if ".." in Path(clean_path).parts:
        raise ValueError(f"Path escapes {BASE_PATH}: {path!r}")
    canonical_url = f"{SITE_ORIGIN}{BASE_PATH}{clean_path}"
    props: list[dict[str, str]] = [
        {"@type": "PropertyValue", "name": "epistemicTag", "value": epistemic_tag},
        {"@type": "PropertyValue", "name": "jsonLogicVersion", "value": jsonlogic_version},
    ]
    if editorial_tag:
        props.append({"@type": "PropertyValue", "name": "editorialTag", "value": editorial_tag})
    if source_sha256:
        props.append({"@type": "PropertyValue", "name": "sourceSha256", "value": source_sha256})

    derived: list[dict[str, str]] = []
    for src in was_derived_from or []:
        src_clean = src.strip()
        if not src_clean:
            continue
        if src_clean.startswith(("http://", "https://")):
            derived.append({"@type": "prov:Entity", "@id": src_clean})
        else:
            rel = unquote(src_clean).lstrip("/")
            if ".." in Path(rel).parts:
                raise ValueError(f"Derived source escapes {BASE_PATH}: {src!r}")
            derived.append({"@type": "prov:Entity", "@id": f"{SITE_ORIGIN}{BASE_PATH}{rel}"})

    doc: dict[str, object] = {
        "@context": {
            "@vocab": "https://schema.org/",
            "prov": "http://www.w3.org/ns/prov#",
        },
        "@type": ["Article", "prov:Entity"],
        "@id": canonical_url,
        "name": title,
        "headline": title,
        "url": canonical_url,
        "datePublished": date_published,
        "description": description,
        "isPartOf": {
            "@type": "CreativeWorkSeries",
            "name": series,
            "url": f"{SITE_ORIGIN}{BASE_PATH}",
        },
        "publisher": {
            "@type": "Organization",
            "name": "ADAM OS // v30.next",
            "url": f"{SITE_ORIGIN}{BASE_PATH}",
        },
        "prov:wasGeneratedBy": {
            "@type": "prov:Activity",
            "name": "scripts/build_pages_site.py",
        },
        "prov:wasAttributedTo": {
            "@type": "prov:SoftwareAgent",
            "name": f"ADAM OS ({jsonlogic_version})",
        },
        "prov:generatedAtTime": date_published,
        "additionalProperty": props,
    }
    if derived:
        doc["prov:wasDerivedFrom"] = derived

    if as_script_tag:
        serialized = json.dumps(doc, indent=2, sort_keys=True).replace("</", "<\\/")
        return f'<script type="application/ld+json">\n{serialized}\n</script>'
    return doc


def generate_site_map(
    out: Path,
    rendered_dossiers: list[dict],
    *,
    epoch: int | None = None,
    cadence_registry: dict | None = None,
) -> dict:
    def _mtime(path: Path) -> int:
        return epoch if epoch is not None else int(path.stat().st_mtime)

    items: list[dict] = [
        {
            "title": "ADAM OS // v30.next Gateway Launchpad",
            "archetype": "gateway",
            "category": "Gateway",
            "path": "index.html",
            "mtime": _mtime(out / "index.html"),
            "skins": True,
            "featured": True,
        },
        {
            "title": "Analytical OS (React + Vite + Zustand + Chart.js)",
            "archetype": "react-app",
            "category": "Analytical OS",
            "path": "analytical-os/",
            "mtime": _mtime(out / "analytical-os" / "index.html"),
            "skins": True,
            "featured": True,
        },
        {
            "title": "ADAM OS v31.1 Zero-Build Single-File Portal",
            "archetype": "single-file-terminal",
            "category": "Terminal",
            "path": "adam_os_v31_1_portal.html",
            "mtime": _mtime(out / "adam_os_v31_1_portal.html"),
            "skins": True,
            "featured": True,
        },
    ]

    legacy_v30 = out / "index_v30_1.html"
    if legacy_v30.is_file():
        items.append(
            {
                "title": _extract_title(legacy_v30, "ADAM OS v30.1 Legacy Launchpad"),
                "archetype": "gateway",
                "category": "Legacy",
                "path": "index_v30_1.html",
                "mtime": int(legacy_v30.stat().st_mtime),
                "skins": False,
                "featured": False,
            }
        )

    for d in rendered_dossiers:
        p = out / d["path"]
        items.append(
            {
                "title": d["title"],
                "archetype": "dossier",
                "category": "Editorial Dossier",
                "path": d["path"],
                "mtime": int(p.stat().st_mtime),
                "skins": True,
                "featured": True,
            }
        )

    if (out / "workstation" / "index.html").is_file():
        items.append(
            {
                "title": "AFOS Universal Standalone Workstation Suite",
                "archetype": "single-file-terminal",
                "category": "Workstation Suite",
                "path": "workstation/index.html",
                "mtime": _mtime(out / "workstation" / "index.html"),
                "skins": False,
                "featured": True,
            }
        )

    if (out / "tutorials" / "index.html").is_file():
        items.append(
            {
                "title": "ADAM OS // Tutorials, Walkthroughs & Live Samples",
                "archetype": "tutorial",
                "category": "Tutorials & Walkthroughs",
                "path": "tutorials/index.html",
                "mtime": _mtime(out / "tutorials" / "index.html"),
                "skins": True,
                "featured": True,
            }
        )

    scan_specs = [
        ("workstation", "single-file-terminal", "Workstation Suite", 12),
        ("tutorials", "tutorial", "Tutorials & Walkthroughs", 16),
        ("publications", "dossier", "Publications", 40),
        ("market-mayhem", "dossier", "Market Mayhem", 12),
        ("fortress-hunt", "single-file-terminal", "Fortress & Hunt", 12),
        ("newsletters", "dossier", "Newsletters", 15),
        ("briefings", "dossier", "Briefings", 15),
        ("data/terminal", "single-file-terminal", "Sovereign Terminals", 10),
        ("showcase", "single-file-terminal", "Showcase", 40),
        ("exports/market_mayhem", "dossier", "Market Mayhem Exports", 25),
    ]
    seen = {it["path"] for it in items}
    for rel_dir, archetype, category, limit in scan_specs:
        base = out / rel_dir
        if not base.is_dir():
            continue
        if epoch is not None:
            html_files = sorted(base.rglob("*.html"), key=lambda p: p.relative_to(out).as_posix())[:limit]
        else:
            html_files = sorted(base.rglob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
        for f in html_files:
            rel = f.relative_to(out).as_posix()
            if rel in seen:
                continue
            seen.add(rel)
            text_head = f.read_text(encoding="utf-8", errors="ignore")[:2048]
            items.append(
                {
                    "title": _extract_title(f, f.stem.replace("_", " ").title()),
                    "archetype": archetype,
                    "category": category,
                    "path": rel,
                    "mtime": int(f.stat().st_mtime),
                    "skins": "skin-engine.js" in text_head or "data-skin" in text_head,
                }
            )

    if (out / "outlook-2027" / "index.html").is_file():
        items.append(
            {
                "title": "2026 Year-End Lookback & 2027 Multi-Quarter Outlook Hub",
                "archetype": "interactive-hub",
                "category": "Annual Outlook",
                "path": "outlook-2027/",
                "mtime": _mtime(out / "outlook-2027" / "index.html"),
                "skins": True,
                "featured": True,
            }
        )
    if (out / "ide" / "jules_ide.html").is_file():
        items.append(
            {
                "title": "Jules Agent Workbench & Web IDE",
                "archetype": "ide",
                "category": "IDE",
                "path": "ide/jules_ide.html",
                "mtime": _mtime(out / "ide" / "jules_ide.html"),
                "skins": True,
                "featured": True,
            }
        )
    if (out / "navigator" / "index.html").is_file():
        items.append(
            {
                "title": "ADAM OS Unified Repo & Surface Navigator",
                "archetype": "gateway",
                "category": "Navigator",
                "path": "navigator/index.html",
                "mtime": _mtime(out / "navigator" / "index.html"),
                "skins": True,
                "featured": True,
            }
        )
    if (out / "directory" / "index.html").is_file():
        items.append(
            {
                "title": "ADAM OS // Surface Directory",
                "archetype": "gateway",
                "category": "Directory",
                "path": "directory/index.html",
                "mtime": _mtime(out / "directory" / "index.html"),
                "skins": True,
                "featured": True,
            }
        )
    for sub_dir, title, cat in (
        ("daily", "ADAM Daily — Automated Daily Market, Credit & Data Center Pulse", "Daily Briefing"),
        ("sectors", "ADAM OS v30.3 — 11-GICS Sector & Industry Analytics", "Sector Analytics"),
        ("datacenter", "ADAM OS v30.3 — Tech Sector & Data Center / AI Infrastructure Monitor", "Data Center Monitor"),
        ("portfolio", "ADAM OS v30.3 — Portfolio Strengths, Weaknesses & Tail-Risk Analytics", "Portfolio Analytics"),
        ("guide", "ADAM OS v30.3 Field Guide, Rating Methodology, Walkthrough & FAQ", "Field Guide & FAQ"),
    ):
        idx_f = out / sub_dir / "index.html"
        if idx_f.is_file():
            items.append(
                {
                    "title": title,
                    "archetype": "dossier" if sub_dir != "guide" else "tutorial",
                    "category": cat,
                    "path": f"{sub_dir}/index.html",
                    "mtime": _mtime(idx_f),
                    "skins": True,
                    "featured": True,
                }
            )
    if (out / "catalog" / "index.html").is_file():
        items.append(
            {
                "title": "ADAM OS // Machine Catalog",
                "archetype": "gateway",
                "category": "Catalog",
                "path": "catalog/index.html",
                "mtime": _mtime(out / "catalog" / "index.html"),
                "skins": True,
                "featured": True,
            }
        )
    if (out / "media" / "index.html").is_file():
        items.append(
            {
                "title": "ADAM OS // Media & Visual Asset Vault",
                "archetype": "gateway",
                "category": "Media Vault",
                "path": "media/index.html",
                "mtime": _mtime(out / "media" / "index.html"),
                "skins": True,
                "featured": True,
            }
        )

    if epoch is not None:
        for it in items:
            it["mtime"] = epoch
        items.sort(key=lambda x: (x.get("path", ""), x.get("title", "")))

    gen_dt = datetime.fromtimestamp(epoch, tz=timezone.utc) if epoch is not None else datetime.now(timezone.utc)
    outlook_dossier = next(
        (d["path"] for d in rendered_dossiers if d.get("slug") == "year-end-2026-outlook-2027"),
        rendered_dossiers[0]["path"] if rendered_dossiers else "outlook-2027/",
    )
    featured = {
        "outlook_2027": {
            "title": "2026 Lookback & 2027 Multi-Quarter Outlook",
            "path": "outlook-2027/",
            "dossierPath": outlook_dossier,
        },
        "market_mayhem": {
            "title": "Market Mayhem — Current Issue",
            "path": "market-mayhem/",
            "dossierPath": rendered_dossiers[0]["path"] if rendered_dossiers else "market-mayhem/",
        },
        "fortress_hunt": {
            "title": "Fortress & Hunt Terminal",
            "path": "fortress-hunt/",
            "portalPath": "adam_os_v31_1_portal.html",
        },
    }

    # Generate deterministic Complete Archive Index (directory/archive.html) on full site builds
    # so every indexed showcase, briefing, export, terminal, and legacy surface is reachable via curated links.
    if (out / "directory" / "index.html").is_file():
        archive_path = out / "directory" / "archive.html"
        grouped: dict[str, list[dict]] = {}
        for it in sorted(items, key=lambda x: (x.get("category", ""), x.get("path", ""))):
            grouped.setdefault(it.get("category", "Other"), []).append(it)
        sections_html: list[str] = []
        for cat in sorted(grouped):
            rows = []
            for it in grouped[cat]:
                p = it["path"].lstrip("/")
                href = html.escape(f"../{p}")
                title_txt = html.escape(it.get("title") or p)
                path_txt = html.escape(p)
                rows.append(
                    f'<li><a href="{href}"><strong>{title_txt}</strong></a> '
                    f'<span class="adam-mono" style="font-size:0.74rem;color:var(--adam-text-muted);">({path_txt})</span></li>'
                )
            sections_html.append(
                f'<section class="adam-panel" style="margin-bottom:1rem;">'
                f'<h2 style="margin:0 0 0.55rem;font-size:1.1rem;">{html.escape(cat)} ({len(rows)})</h2>'
                f'<ul style="margin:0;padding-left:1.2rem;display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:0.4rem 1.2rem;">'
                f'{"".join(rows)}</ul></section>'
            )
        archive_html = (
            '<!DOCTYPE html>\n<html lang="en" data-theme="dark">\n<head>\n'
            '  <meta charset="utf-8" />\n'
            '  <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
            '  <title>ADAM OS // Complete Archive &amp; Collection Index</title>\n'
            '  <link rel="stylesheet" href="../shared/ui/adam_tokens.css" />\n'
            '  <link rel="stylesheet" href="../shared/ui/adam_print.css" media="print" />\n'
            '  <script src="../shared/ui/adam_shell.js" defer></script>\n'
            '</head>\n<body>\n'
            '  <a class="adam-skip-link" href="#main-content">Skip to archive</a>\n'
            '  <div id="adam-shell-mount"></div>\n'
            '  <main id="main-content" class="adam-container" style="padding-top:1.25rem;padding-bottom:2.5rem;">\n'
            '    <p class="adam-mono" style="margin:0;font-size:0.75rem;color:var(--adam-accent-gold);">'
            '<a href="index.html">← Surface Directory</a> &nbsp;·&nbsp; <a href="../showcase/">Showcase</a> &nbsp;·&nbsp; '
            '<a href="../tutorials/">Tutorials</a> &nbsp;·&nbsp; <a href="../workstation/">Workstation Suite</a></p>\n'
            '    <h1 style="margin:0.3rem 0 0.45rem;font-size:1.65rem;">Complete Categorized Archive Index</h1>\n'
            f'    <p style="margin:0 0 1.1rem;max-width:78ch;">Every indexed ADAM OS surface ({len(items)} pages) grouped by collection for zero-JavaScript, crawler, and keyboard navigation.</p>\n'
            + "\n".join(sections_html)
            + "\n  </main>\n</body>\n</html>\n"
        )
        archive_path.write_text(archive_html, encoding="utf-8")
        if "directory/archive.html" not in seen:
            seen.add("directory/archive.html")
            items.append(
                {
                    "title": "ADAM OS // Complete Archive & Collection Index",
                    "archetype": "gateway",
                    "category": "Directory",
                    "path": "directory/archive.html",
                    "mtime": epoch if epoch is not None else int(archive_path.stat().st_mtime),
                    "skins": True,
                    "featured": True,
                }
            )
            if epoch is not None:
                items.sort(key=lambda x: (x.get("path", ""), x.get("title", "")))

    # v2 additive metadata: series, status, editorialTag, prevNext, relatedAssets, orphanFlag (report-only).
    inbound_targets: set[str] = {"index.html"}
    for entry in featured.values():
        for field in ("path", "dossierPath", "portalPath"):
            val = entry.get(field)
            if val:
                inbound_targets.add(val)
                inbound_targets.add(val.rstrip("/"))
                if val.endswith("/"):
                    inbound_targets.add(val + "index.html")

    item_html_info: dict[str, tuple[str | None, list[str]]] = {}
    for it in items:
        rel_path = it["path"]
        target_file = out / (rel_path + "index.html" if rel_path.endswith("/") else rel_path)
        if target_file.is_file():
            ed_tag, hrefs = _inspect_html_surface(target_file)
            item_html_info[rel_path] = (ed_tag, hrefs)
            for h in hrefs:
                resolved = _normalize_inbound_target(out, target_file, h)
                if resolved:
                    inbound_targets.add(resolved)
                    inbound_targets.add(resolved.rstrip("/"))
                    if resolved.endswith("/"):
                        inbound_targets.add(resolved + "index.html")
                    elif resolved.endswith("/index.html"):
                        inbound_targets.add(resolved.removesuffix("index.html"))
        else:
            item_html_info[rel_path] = (None, [])

    # Also include JS-embedded links from index.html for reachability.
    root_index = out / "index.html"
    if root_index.is_file():
        for lnk in local_links(root_index.read_text(encoding="utf-8", errors="ignore")):
            inbound_targets.add(lnk)
            inbound_targets.add(lnk.rstrip("/"))
            if lnk.endswith("/"):
                inbound_targets.add(lnk + "index.html")

    by_series: dict[str, list[dict]] = {}
    for it in items:
        rel_path = it["path"]
        ed_tag, _ = item_html_info.get(rel_path, (None, []))
        series = _infer_series(rel_path, it.get("category", ""))
        it["series"] = series
        it["status"] = _infer_status(rel_path, it.get("category", ""), ed_tag)
        it["editorialTag"] = ed_tag
        by_series.setdefault(series, []).append(it)

    for series_items in by_series.values():
        ordered = sorted(series_items, key=lambda x: x.get("path", ""))
        for idx, it in enumerate(ordered):
            it["prevNext"] = {
                "prev": ordered[idx - 1]["path"] if idx > 0 else None,
                "next": ordered[idx + 1]["path"] if idx + 1 < len(ordered) else None,
            }

    generated_machine_surfaces = frozenset(
        {
            "site_map.json",
            "eval_traces.json",
            "ag-ui.json",
            "adam.manifest.json",
            "api/evals_registry.json",
            "api/empirical_scorecards.json",
            "api/ratings_targets.json",
            "api/sector_analytics.json",
            "api/datacenter_monitor.json",
            "api/portfolio_analytics.json",
            "api/stress_matrix.json",
            "api/dislocations.json",
            "api/daily_briefing.json",
            "api/surface_classification.json",
            "api/pipeline_runs.json",
            ".well-known/agent.json",
            "llms.txt",
            "llms-full.txt",
        }
    )

    cadences_out: dict[str, list[dict]] = {"daily": [], "weekly": [], "quarterly": []}
    cadence_by_path: dict[str, str] = {}
    if isinstance(cadence_registry, dict):
        raw_cads = cadence_registry.get("cadences") if isinstance(cadence_registry.get("cadences"), dict) else {}
        for slot in ("daily", "weekly", "quarterly"):
            entries = raw_cads.get(slot)
            if isinstance(entries, list):
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    rel_p = str(entry.get("path", "")).lstrip("/")
                    ep_tag = str(entry.get("epistemic_tag", "LIVE_OBSERVED"))
                    if ep_tag not in CANONICAL_EPISTEMIC_TAGS:
                        ep_tag = "LIVE_OBSERVED"
                    cadences_out[slot].append(
                        {
                            "slug": str(entry.get("slug", "")),
                            "title": str(entry.get("title", rel_p)),
                            "path": rel_p,
                            "url": str(entry.get("url", f"{BASE_PATH}{rel_p}")),
                            "kind": str(entry.get("kind", "surface")),
                            "epistemicTag": ep_tag,
                            "editorialTag": entry.get("editorial_tag"),
                        }
                    )
                    if rel_p:
                        cadence_by_path[rel_p] = slot

    for it in items:
        rel_path = it["path"]
        if rel_path in cadence_by_path:
            it["cadence"] = cadence_by_path[rel_path]
        elif rel_path.startswith("daily/"):
            it["cadence"] = "daily"
        elif rel_path.startswith("outlook-2027/"):
            it["cadence"] = "quarterly"
        _, hrefs = item_html_info.get(rel_path, (None, []))
        target_file = out / (rel_path + "index.html" if rel_path.endswith("/") else rel_path)
        related: list[str] = []
        if target_file.is_file():
            for h in hrefs:
                resolved = _normalize_inbound_target(out, target_file, h)
                if resolved and resolved != rel_path and (resolved in generated_machine_surfaces or _exists_in_site(out, resolved)):
                    if resolved not in related:
                        related.append(resolved)
        it["relatedAssets"] = sorted(related)[:8]
        norm_key = rel_path.rstrip("/")
        is_reachable = (
            bool(it.get("featured"))
            or rel_path in inbound_targets
            or norm_key in inbound_targets
            or (rel_path.endswith("/") and (rel_path + "index.html") in inbound_targets)
        )
        it["orphanFlag"] = not is_reachable

    payload = {
        "schemaVersion": SITE_MAP_SCHEMA_VERSION,
        "generatedAt": gen_dt.isoformat(),
        "basePath": BASE_PATH,
        "featured": featured,
        "cadences": cadences_out,
        "items": items,
    }
    (out / "site_map.json").write_text(json.dumps(payload, indent=2, sort_keys=bool(epoch is not None)) + "\n", encoding="utf-8")
    return payload


def generate_eval_traces(out: Path, *, epoch: int | None = None) -> None:
    gen_dt = datetime.fromtimestamp(epoch, tz=timezone.utc) if epoch is not None else datetime.now(timezone.utc)
    traces = {
        "schemaVersion": "1.0.0",
        "generatedAt": gen_dt.isoformat(),
        "formula": "Final = L0 * (0.45*G + 0.35*R + 0.20*L)",
        "records": [
            {
                "id": "EVAL-20261211-01",
                "modelFamily": "ADAM-v30.next-SameFamily",
                "generatorSummary": "FOMC +25bps unanimous to 4.00-4.25%, 2027 dot 4.6%; SPX 7,046.57, VIX 26.23, 10Y 4.91%.",
                "challengerCritique": "Verified LIVE_OBSERVED tape matches Dec 10-11 release; zero blending with STRESS_SIM_TAIL.",
                "l0GateScore": 0.916,
                "verdict": "PASS",
            },
            {
                "id": "EVAL-20261211-02",
                "modelFamily": "ADAM-v30.next-SameFamily",
                "generatorSummary": "Fortress & Hunt DSCR waterfall + 65/35 & 75/25 barbell carry executed in deterministic JS.",
                "challengerCritique": "Confirmed arithmetic via independent Python check; OPRA Greeks correctly flagged API_HYDRATE.",
                "l0GateScore": 0.904,
                "verdict": "PASS",
            },
            {
                "id": "EVAL-20261211-03",
                "modelFamily": "ADAM-v30.next-SameFamily",
                "generatorSummary": "Wave 8 FDIC tail stress: Brent $202.10, 10Y 8.20%, VIX 131.40.",
                "challengerCritique": "Challenger verified STRESS_SIM_TAIL badge enforced; escalated for HITL sign-off on tail haircut.",
                "l0GateScore": 0.782,
                "verdict": "HITL",
            },
            {
                "id": "EVAL-20261211-04",
                "modelFamily": "ADAM-v30.next-SameFamily",
                "generatorSummary": "5Y CDS spread estimate synthesized without Markit/Bloomberg feed.",
                "challengerCritique": "L0 invariant tripped (missing external feed); output blocked and replaced with FEED_REQ token.",
                "l0GateScore": 0.0,
                "verdict": "ABORT",
            },
        ],
    }
    (out / "eval_traces.json").write_text(json.dumps(traces, indent=2) + "\n", encoding="utf-8")


def generate_ag_ui_manifest(
    repo: Path,
    out: Path,
    cartridge: dict,
    site_map: dict,
    rendered_dossiers: list[dict],
    *,
    epoch: int | None = None,
) -> dict:
    """Emit deterministic Machine AG-UI manifest, A2A agent card, and llms.txt mirror."""
    gen_dt = datetime.fromtimestamp(epoch, tz=timezone.utc) if epoch is not None else datetime.now(timezone.utc)
    meta = cartridge.get("meta", {})
    visuals = [
        {
            "id": "2026-lookback-regime-map",
            "title": "2026 Year-End Lookback: Macro & Credit Regime Map",
            "path": "assets/visuals/2026-lookback-regime-map.svg",
            "epistemic": "LIVE_OBSERVED",
        },
        {
            "id": "2027-quarterly-horizon-radar",
            "title": "2027 Multi-Quarter Outlook Horizon & Risk Radar",
            "path": "assets/visuals/2027-quarterly-horizon-radar.svg",
            "epistemic": "LIVE_OBSERVED",
        },
        {
            "id": "adam-agui-dual-surface-architecture",
            "title": "ADAM OS Human UI & Machine AG-UI Dual-Surface Architecture",
            "path": "assets/visuals/adam-agui-dual-surface-architecture.svg",
            "epistemic": "LIVE_OBSERVED",
        },
    ]
    existing_visuals = [v for v in visuals if (out / v["path"]).is_file()]
    ag_ui = {
        "schemaVersion": "1.0.0",
        "protocol": "ag-ui/1.0",
        "generatedAt": gen_dt.isoformat(),
        "basePath": BASE_PATH,
        "agent": {
            "name": "ADAM OS // v30.next Static Intelligence Surface",
            "description": "Deterministic neuro-symbolic financial OS with dual Human UI (5 skins) and Machine AG-UI endpoints.",
            "jsonLogicVersion": meta.get("jsonLogicVersion", "pdil_v30.next"),
            "epistemicPolicy": meta.get("epistemicPolicy", ""),
            "validEpistemicTags": ["LIVE_OBSERVED", "STRESS_SIM_TAIL", "FEED_REQ", "API_HYDRATE"],
        },
        "eventTypes": [
            "RUN_STARTED",
            "TOOL_CALL_START",
            "TOOL_CALL_RESULT",
            "STATE_SNAPSHOT",
            "STATE_DELTA",
            "RUN_FINISHED",
            "CUSTOM",
        ],
        "tools": [
            {
                "name": "credit_waterfall",
                "runtime": "assets/js/deterministic-math.js#creditWaterfall",
                "description": "4-tier DSCR / APR leveraged-credit waterfall with covenant breach detection.",
                "epistemicDefault": "LIVE_OBSERVED",
            },
            {
                "name": "barbell_carry",
                "runtime": "assets/js/deterministic-math.js#barbellCarry",
                "description": "Treasury barbell carry, duration, DV01, and rate-shock breakeven calculator.",
                "epistemicDefault": "LIVE_OBSERVED",
            },
            {
                "name": "bsm_greeks",
                "runtime": "assets/js/deterministic-math.js#bsmGreeks",
                "description": "Deterministic Black-Scholes-Merton Greeks fallback for API_HYDRATE chains.",
                "epistemicDefault": "API_HYDRATE",
            },
            {
                "name": "verify_l0_gate",
                "runtime": "assets/js/ag-ui-client.js#verifyL0Gate",
                "description": "Layer-0 multiplicative confidence gate: L0 * (0.45*G + 0.35*R + 0.20*L).",
                "epistemicDefault": "LIVE_OBSERVED",
            },
        ],
        "outlook2027": {
            "hubPath": "outlook-2027/",
            "dossierPath": next(
                (d["path"] for d in rendered_dossiers if d.get("slug") == "year-end-2026-outlook-2027"),
                "outlook-2027/",
            ),
            "runtimeDate": meta.get("runtimeDate", "2026-12-11"),
            "kpiCount": len(cartridge.get("kpis", [])),
            "scenarioCount": len(cartridge.get("scenarios", [])),
        },
        "evergreenVisuals": existing_visuals,
        "endpoints": {
            "siteMap": "site_map.json",
            "evalTraces": "eval_traces.json",
            "cartridge": "assets/cartridges/finance-macro.json",
            "cartridgeSchema": "assets/cartridges/schema.json",
            "llmsTxt": "llms.txt",
            "llmsFullTxt": "llms-full.txt",
            "agentCard": ".well-known/agent.json",
            "adamManifest": "adam.manifest.json",
            "evalsRegistry": "api/evals_registry.json",
            "empiricalScorecards": "api/empirical_scorecards.json",
            "ratingsTargets": "api/ratings_targets.json",
            "sectorAnalytics": "api/sector_analytics.json",
            "datacenterMonitor": "api/datacenter_monitor.json",
            "portfolioAnalytics": "api/portfolio_analytics.json",
            "stressMatrix": "api/stress_matrix.json",
            "dislocations": "api/dislocations.json",
            "dailyBriefing": "api/daily_briefing.json",
            "surfaceClassification": "api/surface_classification.json",
            "pipelineRuns": "api/pipeline_runs.json",
            "coverageHub": "coverage/index.html",
            "sectorsHub": "sectors/",
            "datacenterHub": "datacenter/",
            "portfolioHub": "portfolio/",
            "adamDaily": "daily/",
            "fieldGuide": "guide/",
        },
        "featuredSurfaces": site_map.get("featured", {}),
    }
    sort_keys = bool(epoch is not None)
    (out / "ag-ui.json").write_text(json.dumps(ag_ui, indent=2, sort_keys=sort_keys) + "\n", encoding="utf-8")

    well_known = out / ".well-known"
    well_known.mkdir(parents=True, exist_ok=True)
    agent_card = {
        "schemaVersion": "1.0.0",
        "name": "ADAM OS // v30.3",
        "url": f"https://adamvangrover.github.io{BASE_PATH}",
        "protocols": ["ag-ui/1.0", "w3c-prov-o", "pdil-jsonlogic"],
        "capabilities": {
            "streamingEvents": False,
            "deterministicStaticTools": True,
            "multimodalVisuals": True,
        },
        "manifests": {
            "agUi": f"{BASE_PATH}ag-ui.json",
            "adamManifest": f"{BASE_PATH}adam.manifest.json",
            "evalsRegistry": f"{BASE_PATH}api/evals_registry.json",
            "empiricalScorecards": f"{BASE_PATH}api/empirical_scorecards.json",
            "ratingsTargets": f"{BASE_PATH}api/ratings_targets.json",
            "sectorAnalytics": f"{BASE_PATH}api/sector_analytics.json",
            "datacenterMonitor": f"{BASE_PATH}api/datacenter_monitor.json",
            "portfolioAnalytics": f"{BASE_PATH}api/portfolio_analytics.json",
            "stressMatrix": f"{BASE_PATH}api/stress_matrix.json",
            "dislocations": f"{BASE_PATH}api/dislocations.json",
            "dailyBriefing": f"{BASE_PATH}api/daily_briefing.json",
            "surfaceClassification": f"{BASE_PATH}api/surface_classification.json",
            "pipelineRuns": f"{BASE_PATH}api/pipeline_runs.json",
            "coverageHub": f"{BASE_PATH}coverage/index.html",
            "sectorsHub": f"{BASE_PATH}sectors/",
            "datacenterHub": f"{BASE_PATH}datacenter/",
            "portfolioHub": f"{BASE_PATH}portfolio/",
            "adamDaily": f"{BASE_PATH}daily/",
            "fieldGuide": f"{BASE_PATH}guide/",
            "siteMap": f"{BASE_PATH}site_map.json",
            "evalTraces": f"{BASE_PATH}eval_traces.json",
            "llmsTxt": f"{BASE_PATH}llms.txt",
            "outlook2027": f"{BASE_PATH}outlook-2027/",
        },
    }
    (well_known / "agent.json").write_text(
        json.dumps(agent_card, indent=2, sort_keys=sort_keys) + "\n", encoding="utf-8"
    )

    manifest_src = repo / "adam.manifest.json"
    if manifest_src.is_file():
        (out / "adam.manifest.json").write_text(manifest_src.read_text(encoding="utf-8"), encoding="utf-8")
    (out / "api").mkdir(parents=True, exist_ok=True)
    for src_rel, dst_name in (
        ("evals/registry.json", "evals_registry.json"),
        ("evals/scorecards/pdil_v30_3_empirical.json", "empirical_scorecards.json"),
        ("data/models/universe_summary.json", "ratings_targets.json"),
        ("data/models/sector_analytics.json", "sector_analytics.json"),
        ("data/models/datacenter_monitor.json", "datacenter_monitor.json"),
        ("data/models/portfolio_analytics.json", "portfolio_analytics.json"),
        ("data/models/stress_matrix.json", "stress_matrix.json"),
        ("data/models/dislocations.json", "dislocations.json"),
        ("data/daily_briefing.json", "daily_briefing.json"),
        ("data/surface_classification.json", "surface_classification.json"),
        ("data/pipeline_runs.json", "pipeline_runs.json"),
    ):
        src_f = repo / src_rel
        if src_f.is_file():
            (out / "api" / dst_name).write_text(src_f.read_text(encoding="utf-8"), encoding="utf-8")

    llms_src = repo / "llms.txt"
    llms_base = llms_src.read_text(encoding="utf-8").rstrip() if llms_src.is_file() else "# ADAM OS"
    pages_addendum = (
        "\n\n## Static Pages & Machine AG-UI Endpoints (adamvangrover.github.io/adam/)\n"
        f"- Live 122-Issuer 11-GICS Coverage, Reports (Interactive Sliders & Handoff), 8-Slide IC Decks & Targets: `{BASE_PATH}coverage/`\n"
        f"- Live 11-GICS Sector & Industry Analytics Heatmap: `{BASE_PATH}sectors/` (`{BASE_PATH}api/sector_analytics.json`)\n"
        f"- Live Tech Sector & Data Center / AI Infrastructure Monitor (SEC ASC 842 Leases & MW): `{BASE_PATH}datacenter/` (`{BASE_PATH}api/datacenter_monitor.json`)\n"
        f"- Live Empirical PDIL Calibration & AdamBench Scorecards: `{BASE_PATH}benchmarks.html` (`{BASE_PATH}api/empirical_scorecards.json`)\n"
        f"- Live Portfolio Strengths, Weaknesses & Tail-Risk Dashboard: `{BASE_PATH}portfolio/` (`{BASE_PATH}api/portfolio_analytics.json`)\n"
        f"- Live Fortress & Hunt Quarterly Outlook & Waterfall Terminal: `{BASE_PATH}fortress-hunt/`\n"
        f"- Live Market Mayhem Weekly Macro & Dislocation Desk: `{BASE_PATH}market-mayhem/`\n"
        f"- Live ADAM Daily Morning Briefing: `{BASE_PATH}daily/` (`{BASE_PATH}api/daily_briefing.json`)\n"
        f"- Unified Field Guide, Rating Methodology, Walkthrough & FAQ: `{BASE_PATH}guide/`\n"
        f"- Live Ratings & Target Prices API JSON: `{BASE_PATH}api/ratings_targets.json`\n"
        f"- Live 5-Scenario Macro & Supply-Chain Stress Matrix API JSON: `{BASE_PATH}api/stress_matrix.json`\n"
        f"- Live Credit-vs-Equity Dislocation Scanner API JSON: `{BASE_PATH}api/dislocations.json`\n"
        f"- Surface Provenance & Lifecycle Classification Audit JSON: `{BASE_PATH}api/surface_classification.json`\n"
        f"- Live Pipeline Run Ledger & Process Inspector: `{BASE_PATH}coverage/process.html` (`{BASE_PATH}api/pipeline_runs.json`)\n"
        f"- Unified Hot-Load Capability Manifest (Path A): `{BASE_PATH}adam.manifest.json`\n"
        f"- Canonical Eval & Benchmark Registry: `{BASE_PATH}api/evals_registry.json`\n"
        f"- AG-UI Manifest (`ag-ui/1.0`, deterministic PDIL tools): `{BASE_PATH}ag-ui.json`\n"
        f"- A2A Agent Card: `{BASE_PATH}.well-known/agent.json`\n"
        f"- Full Machine Inventory (`llms-full.txt`): `{BASE_PATH}llms-full.txt`\n"
        f"- Site Map (v{site_map.get('schemaVersion', SITE_MAP_SCHEMA_VERSION)}): `{BASE_PATH}site_map.json`\n"
        f"- Governed Agent Skills Index (`proposal_only`, cross-linked to prompts): `{BASE_PATH}api/skills_index.json`\n"
        f"- Read-Only Operator API Index: `{BASE_PATH}api/`\n"
        f"- Adversarial Eval Traces: `{BASE_PATH}eval_traces.json`\n"
        f"- 2026 Year-End Lookback & 2027 Multi-Quarter Outlook Hub: `{BASE_PATH}outlook-2027/`\n"
        f"- 2026/2027 Annual Print Dossier: `{BASE_PATH}dossiers/year-end-2026-outlook-2027.html`\n"
        f"- Evergreen SVG Visuals: `{BASE_PATH}assets/visuals/2026-lookback-regime-map.svg`, "
        f"`{BASE_PATH}assets/visuals/2027-quarterly-horizon-radar.svg`, "
        f"`{BASE_PATH}assets/visuals/adam-agui-dual-surface-architecture.svg`\n"
    )
    (out / "llms.txt").write_text(llms_base + pages_addendum, encoding="utf-8")

    # Additive _site/llms-full.txt: complete machine catalog + epistemic policy + surface index.
    items_list = site_map.get("items", [])
    orphan_count = sum(1 for it in items_list if it.get("orphanFlag"))
    full_lines = [
        llms_base,
        pages_addendum.rstrip(),
        "",
        "## Machine Catalog Inventory (site_map.json v2)",
        f"- generatedAt: {gen_dt.isoformat()}",
        f"- schemaVersion: {site_map.get('schemaVersion', SITE_MAP_SCHEMA_VERSION)}",
        f"- basePath: {BASE_PATH}",
        f"- indexedSurfaces: {len(items_list)}",
        f"- reportOnlyOrphanCount: {orphan_count}",
        f"- canonicalEpistemicTags: {', '.join(CANONICAL_EPISTEMIC_TAGS)}",
        "",
        "### Indexed Surfaces",
    ]
    for it in items_list:
        ed = f" editorialTag={it['editorialTag']}" if it.get("editorialTag") else ""
        orphan = " orphan=true" if it.get("orphanFlag") else ""
        full_lines.append(
            f"- [{it['title']}]({BASE_PATH}{it['path']}) "
            f"(series={it.get('series', 'general')}, archetype={it.get('archetype', '')}, "
            f"status={it.get('status', 'active')}{ed}{orphan})"
        )
    full_lines.append("")
    (out / "llms-full.txt").write_text("\n".join(full_lines), encoding="utf-8")
    return ag_ui


def _rewrite_and_check_html(out: Path, html_path: Path, *, check_existence: bool = True) -> list[str]:
    rel_file = html_path.relative_to(out).as_posix()
    rel_dir = html_path.parent.relative_to(out).as_posix()
    depth = 0 if rel_dir == "." else len(rel_dir.split("/"))
    prefix = "../" * depth
    content = html_path.read_text(encoding="utf-8")
    violations: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        attr, q, url = match.group("attr"), match.group("q"), match.group("url")
        if url.startswith(IGNORED_SCHEMES) or "$" in url or "{" in url or "}" in url:
            return match.group(0)

        clean_url = url.split("#", 1)[0].split("?", 1)[0]
        if not clean_url:
            return match.group(0)

        if url.startswith(BASE_PATH):
            site_rel = clean_url.removeprefix(BASE_PATH)
            if check_existence and not _exists_in_site(out, site_rel):
                violations.append(f"{rel_file}: missing target -> {url}")
            return match.group(0)

        if url.startswith("/"):
            site_rel = clean_url.lstrip("/")
            rewritten = prefix + url.lstrip("/")
            if check_existence and not _exists_in_site(out, site_rel):
                violations.append(f"{rel_file}: missing target -> {url}")
            return f"{attr}={q}{rewritten}{q}"

        resolved = posixpath.normpath(posixpath.join("" if rel_dir == "." else rel_dir, clean_url))
        if resolved == ".." or resolved.startswith("../"):
            violations.append(f"{rel_file}: escapes {BASE_PATH} root -> {url}")
            return match.group(0)

        if check_existence and not _exists_in_site(out, resolved):
            violations.append(f"{rel_file}: missing target -> {url}")
        return match.group(0)

    updated = LINK_ATTR_RE.sub(_replace, content)
    if updated != content:
        html_path.write_text(updated, encoding="utf-8")
    return violations


def run_path_safety_pass(out: Path, site_map: dict, *, check_existence: bool = True) -> None:
    targets = [
        out / "index.html",
        out / "directory" / "index.html",
        out / "catalog" / "index.html",
        out / "adam_os_v31_1_portal.html",
        out / "analytical-os" / "index.html",
        out / "market-mayhem" / "index.html",
        out / "fortress-hunt" / "index.html",
        out / "outlook-2027" / "index.html",
    ]
    dossiers_dir = out / "dossiers"
    if dossiers_dir.is_dir():
        targets.extend(sorted(dossiers_dir.glob("*.html")))

    violations: list[str] = []
    for t in targets:
        if t.is_file():
            violations.extend(_rewrite_and_check_html(out, t, check_existence=check_existence))

    # Also verify JS-embedded launchpad routes (omniIndex, KIT_GATE, live: true) on root index.html.
    launchpad_path = out / "index.html"
    if check_existence and launchpad_path.is_file():
        for link in sorted(local_links(launchpad_path.read_text(encoding="utf-8"))):
            if not _exists_in_site(out, link):
                violations.append(f"index.html: launchpad link missing from site -> {link}")

    for jf in (out / "site_map.json", out / "eval_traces.json", out / "ag-ui.json"):
        if jf.name == "ag-ui.json" and not jf.is_file():
            continue
        raw = jf.read_text(encoding="utf-8")
        if "../" in raw:
            violations.append(f"{jf.name}: contains '../' escape")

    if check_existence:
        for item in site_map.get("items", []):
            p = item.get("path", "")
            if not p or not _exists_in_site(out, p):
                violations.append(f"site_map.json: item path missing -> {p}")
        for key, entry in site_map.get("featured", {}).items():
            for field in ("path", "dossierPath", "portalPath"):
                val = entry.get(field)
                if val and not _exists_in_site(out, val):
                    violations.append(f"site_map.json: featured.{key}.{field} missing -> {val}")

    if violations:
        raise ValueError("Path-safety and link-existence pass failed:\n" + "\n".join(sorted(set(violations))))


def _rebase_mirrored_public_subdir(out: Path, sub: str) -> None:
    """Rebase relative links after mirroring ``public/<sub>/`` up one level into ``<sub>/``."""
    sub_dir = out / sub
    if not sub_dir.is_dir():
        return
    for html_f in sub_dir.rglob("*.html"):
        nested_depth = len(html_f.relative_to(sub_dir).parts) - 1
        up = re.escape("../" * (1 + nested_depth))
        txt = html_f.read_text(encoding="utf-8", errors="ignore")
        # ``<up>../x`` was the repo root and becomes ``<up>x``; ``<up>x`` was a ``public/`` sibling.
        updated = re.sub(
            rf"""((?:href|src)=["']|url\(["']?)({up})(\.\./)?(?!\.\./)""",
            lambda m: m.group(1) + m.group(2) + ("" if m.group(3) else "public/"),
            txt,
        )
        if updated != txt:
            html_f.write_text(updated, encoding="utf-8")


def build(
    repo: Path,
    out: Path,
    *,
    skip_npm: bool = False,
    legacy_showcase_root: bool = False,
    skip_link_existence: bool = False,
    deterministic: bool = False,
    strict_links: bool = False,
) -> tuple[dict, list[dict]]:
    """Assemble the GitHub Pages artifact in ``out`` and verify all links and path invariants."""
    try:
        from scripts.afos_pages_contracts import (
            build_afos_data_contracts,
            compile_publications,
            stage_curated_showcase,
            verify_strict_links,
        )
    except ImportError:
        from afos_pages_contracts import (
            build_afos_data_contracts,
            compile_publications,
            stage_curated_showcase,
            verify_strict_links,
        )

    epoch = _source_epoch(deterministic)
    out_r = _validate_out_dir(repo, out)
    if out_r.exists():
        shutil.rmtree(out_r)
    out_r.mkdir(parents=True, exist_ok=True)

    if legacy_showcase_root:
        _copy_legacy_showcase_root(repo, out_r)

    cartridge_path = repo / "assets" / "cartridges" / "finance-macro.json"
    cartridge = json.loads(cartridge_path.read_text(encoding="utf-8"))
    build_react_app(repo, out_r, skip_npm=skip_npm)

    for src_rel, dst_rel in COPY_DIRS:
        _copy_tree(repo / src_rel, out_r / dst_rel)

    # Curated showcase staging: ONLY KEEP_FLAGSHIP (10), KEEP_TERMINAL (8) & assets (BURN_LEGACY excluded)
    curated_terminals = stage_curated_showcase(repo, out_r)

    # Mirror public/market-mayhem, public/fortress-hunt, and shared root assets into out/
    # Note: public/market-mayhem takes precedence over root market-mayhem/ on filename collisions.
    for sub in ("market-mayhem", "fortress-hunt", "outlook-2027", "tutorials", "daily", "guide", "sectors", "datacenter", "portfolio"):
        _copy_tree(repo / "public" / sub, out_r / sub)
        _rebase_mirrored_public_subdir(out_r, sub)

    public_dir = repo / "public"
    if public_dir.is_dir():
        for asset_file in sorted(public_dir.glob("*")):
            if asset_file.is_file() and asset_file.name != "index.html":
                _copy_file(asset_file, out_r / asset_file.name)

    _copy_file(repo / "adam_os_v31_1_portal.html", out_r / "adam_os_v31_1_portal.html")
    _copy_legacy_secondary_page(repo, out_r, "index_v30_1.html")

    # Stage Jules Web IDE (archetype: ide, skins: true) and Unified Navigator Hub
    ide_src = repo / "src" / "jules" / "ide" / "static" / "jules_ide.html"
    if ide_src.is_file():
        _copy_file(ide_src, out_r / "ide" / "jules_ide.html")
    nav_src = repo / "adam-os" / "navigator.html"
    if nav_src.is_file():
        _copy_file(nav_src, out_r / "navigator" / "index.html")
    manifest_src = repo / "adam-os" / "manifest.yaml"
    if manifest_src.is_file():
        _copy_file(manifest_src, out_r / "manifest.yaml")

    build_workstation_suite(repo, out_r, deterministic=(epoch is not None))
    coverage_src = repo / "reports" / "coverage"
    if coverage_src.is_dir():
        _copy_tree(coverage_src, out_r / "coverage")
    compiled_publications = compile_publications(repo, out_r, epoch=epoch)
    rendered_dossiers = render_dossiers(repo, out_r, cartridge)
    render_launchpad(repo, out_r, epoch=epoch)
    render_media_gallery(repo, out_r, epoch=epoch)
    cadence_registry: dict | None = None
    cadence_file = repo / "data" / "publications" / "cadence_registry.json"
    if cadence_file.is_file():
        try:
            cadence_registry = json.loads(cadence_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cadence_registry = None
    site_map = generate_site_map(out_r, rendered_dossiers, epoch=epoch, cadence_registry=cadence_registry)
    build_afos_data_contracts(
        repo,
        out_r,
        publications=compiled_publications,
        terminals=curated_terminals,
        site_map=site_map,
        epoch=epoch,
    )
    generate_eval_traces(out_r, epoch=epoch)
    generate_ag_ui_manifest(repo, out_r, cartridge, site_map, rendered_dossiers, epoch=epoch)
    try:
        try:
            from scripts.build_readonly_endpoints import build_readonly_endpoints
        except ImportError:
            from build_readonly_endpoints import build_readonly_endpoints

        build_readonly_endpoints(repo=repo, out_dir=out_r / "api", deterministic=(epoch is not None))
    except ImportError:
        pass
    (out_r / ".nojekyll").write_text("", encoding="utf-8")

    run_path_safety_pass(out_r, site_map, check_existence=not skip_link_existence)
    if strict_links:
        strict_errors = verify_strict_links(out_r)
        if strict_errors:
            raise ValueError("Strict link verification failed:\n" + "\n".join(strict_errors))
    if epoch is not None:
        _normalize_deterministic_tree(out_r, epoch)
    return site_map, rendered_dossiers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ADAM OS GitHub Pages artifact into _site/ (or --out DIR).")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "_site", help="Output directory (in-repo must be _site/)")
    parser.add_argument("--skip-npm", action="store_true", help="Reuse prebuilt analytical-os-template/dist/")
    parser.add_argument(
        "--legacy-showcase-root",
        action="store_true",
        help="Also mirror non-index showcase/ files at the site root for legacy URL compatibility.",
    )
    parser.add_argument(
        "--skip-link-existence",
        action="store_true",
        help="Keep path-escape checks enabled but skip strict target-existence verification.",
    )
    parser.add_argument(
        "--strict-links",
        action="store_true",
        help="Fail non-zero on any broken internal link, missing image/asset, or escaping relative path across _site/.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Pin timestamps (SOURCE_DATE_EPOCH), sort walks, and normalize line endings for byte-identical builds.",
    )
    parser.add_argument(
        "--verify-hash",
        action="store_true",
        help="Rebuild deterministically into a temp directory and assert identical SHA-256 over _site/.",
    )
    args = parser.parse_args(argv)

    halt_path = _check_kill_latch(REPO_ROOT)
    if halt_path is not None:
        print(f"HOLD: kill latch set ({halt_path})", file=sys.stderr)
        return HOLD

    deterministic = args.deterministic or args.verify_hash
    try:
        site_map, rendered_dossiers = build(
            REPO_ROOT,
            args.out,
            skip_npm=args.skip_npm,
            legacy_showcase_root=args.legacy_showcase_root,
            skip_link_existence=args.skip_link_existence,
            deterministic=deterministic,
            strict_links=args.strict_links,
        )
        site_hash = compute_site_hash(args.out) if deterministic else None
        if args.verify_hash:
            import tempfile

            with tempfile.TemporaryDirectory(prefix="adam_pages_verify_") as tmp:
                verify_out = Path(tmp) / "_site"
                build(
                    REPO_ROOT,
                    verify_out,
                    skip_npm=True,
                    legacy_showcase_root=args.legacy_showcase_root,
                    skip_link_existence=args.skip_link_existence,
                    deterministic=True,
                    strict_links=args.strict_links,
                )
                second_hash = compute_site_hash(verify_out)
                if second_hash != site_hash:
                    print(f"FAIL: deterministic hash drift ({site_hash} != {second_hash})", file=sys.stderr)
                    return FAIL
    except (ValueError, RuntimeError, FileNotFoundError, OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return FAIL

    hash_msg = f" sha256={site_hash[:16]}" if site_hash else ""
    print(
        f"PASS: assembled {args.out} "
        f"({len(site_map['items'])} indexed surfaces, {len(rendered_dossiers)} dossier(s){hash_msg})."
    )
    return PASS


if __name__ == "__main__":
    sys.exit(main())