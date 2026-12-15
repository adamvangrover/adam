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
import hashlib
import html
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = "/adam/"
DEFAULT_SOURCE_DATE_EPOCH = 1797019200

PASS, HOLD, FAIL = 0, 2, 4

TREES = (
    "showcase",
    "public",
    "docs",
    "reports",
    "exports",
    "newsletters",
    "briefings",
    "assets",
    "market-mayhem",
    "data",
)

COPY_DIRS = [
    ("assets", "assets"),
    ("showcase", "showcase"),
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


def build_react_app(repo: Path, out: Path, *, skip_npm: bool, allow_missing_dist: bool = False) -> None:
    react_dir = repo / "analytical-os-template"
    if not skip_npm:
        npm_bin = shutil.which("npm")
        if not npm_bin:
            raise RuntimeError("npm not found on PATH; pass --skip-npm if dist/ is prebuilt.")
        subprocess.run([npm_bin, "ci", "--no-audit", "--no-fund"], cwd=react_dir, check=True)
        subprocess.run([npm_bin, "run", "build"], cwd=react_dir, check=True)
    dist_dir = react_dir / "dist"
    if not dist_dir.is_dir():
        if not allow_missing_dist:
            raise RuntimeError(f"Expected built React output at {dist_dir}")
        fallback_dir = out / "analytical-os"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        (fallback_dir / "index.html").write_text(
            "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
            "<title>Analytical OS (Prebuild Required)</title></head>"
            "<body><main><h1>Analytical OS</h1>"
            "<p>Run npm run build in analytical-os-template/ to populate dist/.</p>"
            "</main></body></html>\n",
            encoding="utf-8",
        )
        return
    _copy_tree(dist_dir, out / "analytical-os")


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


def _build_epoch(deterministic: bool) -> int:
    raw = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if raw.isdigit():
        return int(raw)
    if deterministic:
        return DEFAULT_SOURCE_DATE_EPOCH
    return int(datetime.now(timezone.utc).timestamp())


def compute_site_hash(site_dir: Path) -> str:
    """Compute a deterministic SHA-256 over all files in ``site_dir`` in sorted POSIX path order."""
    h = hashlib.sha256()
    files = sorted((p for p in site_dir.rglob("*") if p.is_file()), key=lambda p: p.relative_to(site_dir).as_posix())
    for f in files:
        rel = f.relative_to(site_dir).as_posix().encode("utf-8")
        h.update(rel + b"\x00")
        h.update(f.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def paginate_market_mayhem(out: Path, max_bytes: int = 2_000_000) -> int:
    """Paginate oversized HTML files under ``exports/market_mayhem/`` into deterministic chunks."""
    mm_dir = out / "exports" / "market_mayhem"
    if not mm_dir.is_dir():
        return 0
    paginated = 0
    for html_f in sorted(mm_dir.glob("*.html")):
        if html_f.name.endswith("_index.html") or "_part" in html_f.stem:
            continue
        raw = html_f.read_bytes()
        if len(raw) <= max_bytes:
            continue
        text = raw.decode("utf-8", errors="ignore")
        chunk_size = max(max_bytes // 2, 1024)
        chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
        links: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            part_name = f"{html_f.stem}_part{idx}.html"
            (mm_dir / part_name).write_text(
                f"<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
                f"<title>{html.escape(html_f.stem)} Part {idx}/{len(chunks)}</title></head>"
                f"<body><nav><a href='{html.escape(html_f.name)}'>Index</a></nav>"
                f"<pre>{html.escape(chunk)}</pre></body></html>\n",
                encoding="utf-8",
            )
            links.append(f"<li><a href='{html.escape(part_name)}'>Part {idx} of {len(chunks)}</a></li>")
        html_f.write_text(
            f"<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
            f"<title>{html.escape(html_f.stem)} (Paginated)</title></head>"
            f"<body><h1>{html.escape(html_f.stem)}</h1><ul>{''.join(links)}</ul></body></html>\n",
            encoding="utf-8",
        )
        paginated += 1
    return paginated


def render_launchpad(repo: Path, out: Path, *, deterministic: bool = False) -> None:
    tmpl = (repo / "scripts" / "templates" / "launchpad.html").read_text(encoding="utf-8")
    epoch = _build_epoch(deterministic)
    now = datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d")
    (out / "index.html").write_text(tmpl.replace("{{BUILD_DATE}}", now), encoding="utf-8")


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


def generate_site_map(out: Path, rendered_dossiers: list[dict], *, deterministic: bool = False) -> dict:
    epoch = _build_epoch(deterministic)

    def _mtime(p: Path) -> int:
        return epoch if deterministic else int(p.stat().st_mtime)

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
            "mtime": _mtime(out / "analytical-os" / "index.html") if (out / "analytical-os" / "index.html").is_file() else epoch,
            "skins": True,
            "featured": True,
        },
        {
            "title": "ADAM OS v31.1 Zero-Build Single-File Portal",
            "archetype": "single-file-terminal",
            "category": "Terminal",
            "path": "adam_os_v31_1_portal.html",
            "mtime": _mtime(out / "adam_os_v31_1_portal.html") if (out / "adam_os_v31_1_portal.html").is_file() else epoch,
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
                "mtime": _mtime(legacy_v30),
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
                "mtime": _mtime(p),
                "skins": True,
                "featured": True,
            }
        )

    scan_specs = [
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
        if deterministic:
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
                    "mtime": _mtime(f),
                    "skins": "skin-engine.js" in text_head or "data-skin" in text_head,
                }
            )

    payload = {
        "generatedAt": datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(),
        "basePath": BASE_PATH,
        "featured": {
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
        },
        "items": items,
    }
    (out / "site_map.json").write_text(json.dumps(payload, indent=2, sort_keys=deterministic) + "\n", encoding="utf-8")
    return payload


def generate_eval_traces(out: Path, *, deterministic: bool = False) -> None:
    epoch = _build_epoch(deterministic)
    traces = {
        "schemaVersion": "1.0.0",
        "generatedAt": datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(),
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
        out / "adam_os_v31_1_portal.html",
        out / "analytical-os" / "index.html",
        out / "market-mayhem" / "index.html",
        out / "fortress-hunt" / "index.html",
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

    for jf in (out / "site_map.json", out / "eval_traces.json"):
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


def _build_legacy_minimal(repo: Path, out_r: Path) -> list[str]:
    """Legacy-compatible minimal build for fixture repos without cartridge/template assets."""
    _copy_legacy_showcase_root(repo, out_r)
    for tree in TREES:
        _copy_tree(repo / tree, out_r / tree)
    if (repo / "index.html").is_file():
        _copy_file(repo / "index.html", out_r / "index.html")
    _copy_legacy_secondary_page(repo, out_r, "index_v30_1.html")
    (out_r / ".nojekyll").write_text("", encoding="utf-8")
    missing: list[str] = []
    idx = out_r / "index.html"
    if idx.is_file():
        for link in sorted(local_links(idx.read_text(encoding="utf-8", errors="ignore"))):
            if not _exists_in_site(out_r, link):
                missing.append(link)
    return missing


def build(
    repo: Path,
    out: Path,
    *,
    skip_npm: bool = False,
    allow_missing_dist: bool = False,
    legacy_showcase_root: bool = False,
    skip_link_existence: bool = False,
    deterministic: bool = False,
    max_mm_bytes: int = 2_000_000,
) -> tuple[dict, list[dict]] | list[str]:
    """Assemble the GitHub Pages artifact in ``out`` and verify all links and path invariants."""
    out_r = _validate_out_dir(repo, out)
    if out_r.exists():
        shutil.rmtree(out_r)
    out_r.mkdir(parents=True, exist_ok=True)

    cartridge_path = repo / "assets" / "cartridges" / "finance-macro.json"
    launchpad_tmpl = repo / "scripts" / "templates" / "launchpad.html"
    if not cartridge_path.is_file() and not launchpad_tmpl.is_file():
        return _build_legacy_minimal(repo, out_r)

    if legacy_showcase_root:
        _copy_legacy_showcase_root(repo, out_r)

    cartridge = json.loads(cartridge_path.read_text(encoding="utf-8"))
    if (repo / "analytical-os-template" / "package.json").is_file():
        build_react_app(repo, out_r, skip_npm=skip_npm, allow_missing_dist=allow_missing_dist)

    for src_rel, dst_rel in COPY_DIRS:
        _copy_tree(repo / src_rel, out_r / dst_rel)

    paginate_market_mayhem(out_r, max_bytes=max_mm_bytes)

    # Mirror public/market-mayhem, public/fortress-hunt, and shared root assets into out/
    # Note: public/market-mayhem takes precedence over root market-mayhem/ on filename collisions.
    for sub in ("market-mayhem", "fortress-hunt"):
        _copy_tree(repo / "public" / sub, out_r / sub)
        _rebase_mirrored_public_subdir(out_r, sub)

    public_dir = repo / "public"
    if public_dir.is_dir():
        for asset_file in sorted(public_dir.glob("*")):
            if asset_file.is_file() and asset_file.name != "index.html":
                _copy_file(asset_file, out_r / asset_file.name)

    if (repo / "adam_os_v31_1_portal.html").is_file():
        _copy_file(repo / "adam_os_v31_1_portal.html", out_r / "adam_os_v31_1_portal.html")
    _copy_legacy_secondary_page(repo, out_r, "index_v30_1.html")

    rendered_dossiers = render_dossiers(repo, out_r, cartridge)
    render_launchpad(repo, out_r, deterministic=deterministic)
    site_map = generate_site_map(out_r, rendered_dossiers, deterministic=deterministic)
    generate_eval_traces(out_r, deterministic=deterministic)
    (out_r / ".nojekyll").write_text("", encoding="utf-8")

    run_path_safety_pass(out_r, site_map, check_existence=not skip_link_existence)
    return site_map, rendered_dossiers


def build_site(
    repo: Path,
    *,
    out_dir: Path,
    deterministic: bool = True,
    skip_npm: bool = False,
    allow_missing_dist: bool = False,
    max_mm_bytes: int = 2_000_000,
) -> dict:
    """High-level builder returning site_map, rendered_dossiers, and deterministic build_hash."""
    res = build(
        repo,
        out_dir,
        skip_npm=skip_npm,
        allow_missing_dist=allow_missing_dist,
        deterministic=deterministic,
        max_mm_bytes=max_mm_bytes,
    )
    if isinstance(res, list):
        return {"missing": res, "build_hash": compute_site_hash(out_dir)}
    site_map, rendered_dossiers = res
    return {
        "site_map": site_map,
        "rendered_dossiers": rendered_dossiers,
        "build_hash": compute_site_hash(out_dir),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ADAM OS GitHub Pages artifact into _site/ (or --out DIR).")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "_site", help="Output directory (in-repo must be _site/)")
    parser.add_argument("--skip-npm", action="store_true", help="Reuse prebuilt analytical-os-template/dist/")
    parser.add_argument("--deterministic", action="store_true", help="Use SOURCE_DATE_EPOCH and sorted order for byte-identical builds")
    parser.add_argument("--verify-hash", action="store_true", help="Rebuild into a second temp dir and verify identical SHA-256 hash")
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
    args = parser.parse_args(argv)

    halt_path = _check_kill_latch(REPO_ROOT)
    if halt_path is not None:
        print(f"HOLD: kill latch set ({halt_path})", file=sys.stderr)
        return HOLD

    deterministic = args.deterministic or args.verify_hash
    try:
        res = build(
            REPO_ROOT,
            args.out,
            skip_npm=args.skip_npm,
            legacy_showcase_root=args.legacy_showcase_root,
            skip_link_existence=args.skip_link_existence,
            deterministic=deterministic,
        )
        site_hash = compute_site_hash(args.out)
        if args.verify_hash:
            with tempfile.TemporaryDirectory(prefix="adam_site_verify_") as td:
                second_out = Path(td) / "_site"
                build(
                    REPO_ROOT,
                    second_out,
                    skip_npm=True,
                    legacy_showcase_root=args.legacy_showcase_root,
                    skip_link_existence=args.skip_link_existence,
                    deterministic=True,
                )
                second_hash = compute_site_hash(second_out)
                if second_hash != site_hash:
                    raise RuntimeError(f"Non-deterministic build: {site_hash} != {second_hash}")
    except (ValueError, RuntimeError, FileNotFoundError, OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return FAIL

    if isinstance(res, tuple):
        site_map, rendered_dossiers = res
        print(
            f"PASS: assembled {args.out} "
            f"({len(site_map['items'])} indexed surfaces, {len(rendered_dossiers)} dossier(s), sha256={site_hash[:16]})."
        )
    else:
        print(f"PASS: assembled {args.out} (sha256={site_hash[:16]}).")
    return PASS


if __name__ == "__main__":
    sys.exit(main())