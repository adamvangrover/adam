#!/usr/bin/env python3
"""Assemble the unified GitHub Pages site into _site/ for /adam/ deployment."""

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
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "_site"
TEMPLATE_DIR = REPO_ROOT / "scripts" / "templates"
CARTRIDGE_PATH = REPO_ROOT / "assets" / "cartridges" / "finance-macro.json"
REACT_DIR = REPO_ROOT / "analytical-os-template"

COPY_DIRS = [
    ("assets", "assets"),
    ("showcase", "showcase"),
    ("public", "public"),
    ("newsletters", "newsletters"),
    ("briefings", "briefings"),
    ("exports/market_mayhem", "exports/market_mayhem"),
    ("market-mayhem", "market-mayhem"),
    ("data/terminal", "data/terminal"),
]

LINK_ATTR_RE = re.compile(r"""(?P<attr>\b(?:href|src))=(?P<q>["'])(?P<url>[^"']+)(?P=q)""")
IGNORED_SCHEMES = ("http://", "https://", "mailto:", "data:", "javascript:", "#", "tel:")


def _badge_html(tag: str) -> str:
    cls = "adam-badge-live" if tag == "LIVE_OBSERVED" else ("adam-badge-sim" if tag == "STRESS_SIM_TAIL" else "adam-badge-feed")
    label = "LIVE" if tag == "LIVE_OBSERVED" else ("SIM TAIL" if tag == "STRESS_SIM_TAIL" else tag)
    return f'<span class="adam-badge {cls}">{html.escape(label)}</span>'


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git", "node_modules", "__pycache__"))


def build_react_app(skip_npm: bool) -> None:
    if not skip_npm:
        npm_bin = shutil.which("npm")
        if not npm_bin:
            raise RuntimeError("npm not found on PATH; pass --skip-npm if dist/ is prebuilt.")
        subprocess.run([npm_bin, "ci", "--no-audit", "--no-fund"], cwd=REACT_DIR, check=True)
        subprocess.run([npm_bin, "run", "build"], cwd=REACT_DIR, check=True)
    dist_dir = REACT_DIR / "dist"
    if not dist_dir.is_dir():
        raise RuntimeError(f"Expected built React output at {dist_dir}")
    _copy_tree(dist_dir, SITE_DIR / "analytical-os")


def render_dossiers(cartridge: dict) -> list[dict]:
    tmpl = (TEMPLATE_DIR / "dossier.html").read_text(encoding="utf-8")
    out_dir = SITE_DIR / "dossiers"
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict] = []
    jsonlogic_ver = cartridge.get("meta", {}).get("jsonLogicVersion", "pdil_v30.next")

    for d in cartridge.get("dossiers", []):
        slug = d["slug"]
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


def render_launchpad() -> None:
    tmpl = (TEMPLATE_DIR / "launchpad.html").read_text(encoding="utf-8")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    (SITE_DIR / "index.html").write_text(tmpl.replace("{{BUILD_DATE}}", now), encoding="utf-8")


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


def generate_site_map(rendered_dossiers: list[dict]) -> dict:
    items: list[dict] = [
        {
            "title": "ADAM OS // v30.next Gateway Launchpad",
            "archetype": "gateway",
            "category": "Gateway",
            "path": "index.html",
            "mtime": int((SITE_DIR / "index.html").stat().st_mtime),
            "skins": True,
            "featured": True,
        },
        {
            "title": "Analytical OS (React + Vite + Zustand + Chart.js)",
            "archetype": "react-app",
            "category": "Analytical OS",
            "path": "analytical-os/",
            "mtime": int((SITE_DIR / "analytical-os" / "index.html").stat().st_mtime),
            "skins": True,
            "featured": True,
        },
        {
            "title": "ADAM OS v31.1 Zero-Build Single-File Portal",
            "archetype": "single-file-terminal",
            "category": "Terminal",
            "path": "adam_os_v31_1_portal.html",
            "mtime": int((SITE_DIR / "adam_os_v31_1_portal.html").stat().st_mtime),
            "skins": True,
            "featured": True,
        },
    ]

    for d in rendered_dossiers:
        p = SITE_DIR / d["path"]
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
        base = SITE_DIR / rel_dir
        if not base.is_dir():
            continue
        html_files = sorted(base.rglob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
        for f in html_files:
            rel = f.relative_to(SITE_DIR).as_posix()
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

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "basePath": "/adam/",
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
    (SITE_DIR / "site_map.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def generate_eval_traces() -> None:
    traces = {
        "schemaVersion": "1.0.0",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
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
    (SITE_DIR / "eval_traces.json").write_text(json.dumps(traces, indent=2) + "\n", encoding="utf-8")


def _rewrite_and_check_html(html_path: Path) -> list[str]:
    rel_dir = html_path.parent.relative_to(SITE_DIR).as_posix()
    depth = 0 if rel_dir == "." else len(rel_dir.split("/"))
    prefix = "../" * depth
    content = html_path.read_text(encoding="utf-8")
    violations: list[str] = []

    def _replace(match: re.Match) -> str:
        attr, q, url = match.group("attr"), match.group("q"), match.group("url")
        if url.startswith(IGNORED_SCHEMES) or url.startswith("/adam/"):
            return match.group(0)
        if url.startswith("/"):
            rewritten = prefix + url.lstrip("/")
            return f"{attr}={q}{rewritten}{q}"
        resolved = posixpath.normpath(posixpath.join("" if rel_dir == "." else rel_dir, url.split("?")[0].split("#")[0]))
        if resolved == ".." or resolved.startswith("../"):
            violations.append(f"{html_path.relative_to(SITE_DIR).as_posix()}: escapes /adam/ root -> {url}")
        return match.group(0)

    updated = LINK_ATTR_RE.sub(_replace, content)
    if updated != content:
        html_path.write_text(updated, encoding="utf-8")
    return violations


def run_path_safety_pass() -> None:
    targets = [
        SITE_DIR / "index.html",
        SITE_DIR / "adam_os_v31_1_portal.html",
        SITE_DIR / "analytical-os" / "index.html",
        SITE_DIR / "market-mayhem" / "index.html",
        SITE_DIR / "fortress-hunt" / "index.html",
    ]
    dossiers_dir = SITE_DIR / "dossiers"
    if dossiers_dir.is_dir():
        targets.extend(sorted(dossiers_dir.glob("*.html")))

    violations: list[str] = []
    for t in targets:
        if t.is_file():
            violations.extend(_rewrite_and_check_html(t))

    for jf in (SITE_DIR / "site_map.json", SITE_DIR / "eval_traces.json"):
        raw = jf.read_text(encoding="utf-8")
        if "../" in raw:
            violations.append(f"{jf.name}: contains '../' escape")

    if violations:
        raise RuntimeError("Path-safety pass failed:\n" + "\n".join(violations))


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ADAM OS GitHub Pages artifact in _site/.")
    parser.add_argument("--skip-npm", action="store_true", help="Reuse prebuilt analytical-os-template/dist/")
    args = parser.parse_args()

    if SITE_DIR.exists():
        shutil.rmtree(SITE_DIR)
    SITE_DIR.mkdir(parents=True, exist_ok=True)

    cartridge = json.loads(CARTRIDGE_PATH.read_text(encoding="utf-8"))
    build_react_app(skip_npm=args.skip_npm)

    for src_rel, dst_rel in COPY_DIRS:
        _copy_tree(REPO_ROOT / src_rel, SITE_DIR / dst_rel)

    # Mirror public/market-mayhem, public/fortress-hunt, and shared root assets into _site/
    for sub in ("market-mayhem", "fortress-hunt"):
        _copy_tree(REPO_ROOT / "public" / sub, SITE_DIR / sub)
        for html_f in (SITE_DIR / sub).glob("*.html"):
            txt = html_f.read_text(encoding="utf-8", errors="ignore")
            # Rebase depth-2 relative refs (from public/<sub>/) to depth-1 (<sub>/)
            txt = (
                txt.replace('href="../../', 'href="../')
                .replace('src="../../', 'src="../')
                .replace("url('../../", "url('../")
                .replace('url("../../', 'url("../')
            )
            html_f.write_text(txt, encoding="utf-8")
    for asset_file in (REPO_ROOT / "public").glob("*"):
        if asset_file.is_file() and asset_file.name != "index.html":
            shutil.copy2(asset_file, SITE_DIR / asset_file.name)

    shutil.copy2(REPO_ROOT / "adam_os_v31_1_portal.html", SITE_DIR / "adam_os_v31_1_portal.html")
    rendered_dossiers = render_dossiers(cartridge)
    render_launchpad()
    site_map = generate_site_map(rendered_dossiers)
    generate_eval_traces()
    (SITE_DIR / ".nojekyll").write_text("", encoding="utf-8")

    run_path_safety_pass()
    print(f"Built _site/ successfully: {len(site_map['items'])} indexed surfaces, {len(rendered_dossiers)} dossier(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
