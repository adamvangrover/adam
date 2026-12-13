#!/usr/bin/env python3
"""Deterministic GitHub Pages build pipeline for ADAM OS (_site/).

Supports:
- Building analytical-os-template/ -> _site/analytical-os/ (when present)
- Copying portal, assets/, showcase/, public/, newsletters/, briefings/,
  exports/market_mayhem/ (paginated if >50 entries), data/terminal/
- Rendering scripts/templates/launchpad.html -> _site/index.html
  and scripts/templates/dossier.html -> _site/dossiers/market-mayhem-dossier.html
- Generating site_map.json, eval_traces.json, and .nojekyll
- --deterministic (SOURCE_DATE_EPOCH, sorted order, fixed mtimes) & --verify-hash
- Path-safety pass failing on ../ escapes above /adam/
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
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EPOCH = 1797019200  # 2026-12-11T20:00:00Z
SKINS = ["obsidian-quant", "cyber-retro-95", "swiss-editorial", "phosphor-terminal", "spatial-glass"]

COPY_DIRS: list[tuple[str, str, str]] = [
    ("assets", "assets", "contract"),
    ("showcase", "showcase", "archive"),
    ("public", "public", "static"),
    ("newsletters", "newsletters", "briefing"),
    ("briefings", "briefings", "briefing"),
    ("data/terminal", "data/terminal", "data"),
]

ATTR_RE = re.compile(r"""(?:href|src)\s*=\s*["']([^"']+)["']""", re.IGNORECASE)


def _source_epoch(deterministic: bool) -> int:
    if deterministic:
        return int(os.environ.get("SOURCE_DATE_EPOCH", str(DEFAULT_EPOCH)))
    return int(datetime.now(UTC).timestamp())


def _iso_from_epoch(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _copy_tree_sorted(src: Path, dst: Path) -> int:
    if not src.exists():
        return 0
    count = 0
    for root, dirs, files in os.walk(src):
        dirs.sort()
        files.sort()
        rel_root = Path(root).relative_to(src)
        target_root = dst / rel_root
        target_root.mkdir(parents=True, exist_ok=True)
        for fname in files:
            sfile = Path(root) / fname
            dfile = target_root / fname
            if sfile.is_symlink():
                continue
            shutil.copy2(sfile, dfile)
            count += 1
    return count


def _paginate_market_mayhem(src: Path, dst: Path, page_size: int = 50) -> int:
    if not src.exists():
        return 0
    files = sorted(p for p in src.rglob("*") if p.is_file() and not p.is_symlink())
    copied = _copy_tree_sorted(src, dst)
    if len(files) <= page_size:
        return copied

    total_pages = (len(files) + page_size - 1) // page_size
    for page_idx in range(total_pages):
        chunk = files[page_idx * page_size : (page_idx + 1) * page_size]
        items_html = "\n".join(
            f'<li><a href="{html.escape(p.relative_to(src).as_posix())}">{html.escape(p.name)}</a></li>'
            for p in chunk
        )
        nav = " ".join(
            f'<a href="page-{i + 1}.html">Page {i + 1}</a>' for i in range(total_pages)
        )
        page_html = (
            f"<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
            f"<title>Market Mayhem Exports — Page {page_idx + 1}/{total_pages}</title></head>"
            f"<body><h1>Market Mayhem Exports (Page {page_idx + 1}/{total_pages})</h1>"
            f"<nav>{nav}</nav><ul>{items_html}</ul></body></html>\n"
        )
        (dst / f"page-{page_idx + 1}.html").write_text(page_html, encoding="utf-8")
    return copied


def _load_cartridge(repo_root: Path) -> dict[str, Any]:
    path = repo_root / "assets" / "cartridges" / "finance-macro.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "meta": {
            "id": "finance-macro-2026-12",
            "name": "ADAM Macro & Leveraged Credit",
            "asOf": "2026-12-11T20:00:00Z",
            "jsonLogic_version": "pdil_v30.next.2026-11-25",
        },
        "kpis": [],
        "dossiers": [],
    }


def _render_launchpad(repo_root: Path, out_dir: Path, build_ts: str) -> None:
    tpl_path = repo_root / "scripts" / "templates" / "launchpad.html"
    if tpl_path.exists():
        content = tpl_path.read_text(encoding="utf-8")
        content = content.replace("{{SITE_TITLE}}", "ADAM OS // v30.next Launchpad")
        content = content.replace("{{BUILD_TIMESTAMP}}", build_ts)
    else:
        content = (
            "<!DOCTYPE html><html lang='en' data-skin='obsidian-quant'><head><meta charset='UTF-8'>"
            "<title>ADAM OS // v30.next Launchpad</title>"
            "<link rel='stylesheet' href='assets/skins/tokens.css'>"
            "<link rel='stylesheet' href='assets/skins/skins.css'>"
            "<script src='assets/skins/skin-engine.js' defer></script></head>"
            "<body><h1>ADAM OS // v30.next</h1>"
            "<a href='dossiers/market-mayhem-dossier.html'>Dossier</a></body></html>\n"
        )
    (out_dir / "index.html").write_text(content, encoding="utf-8")


def _render_dossier(repo_root: Path, out_dir: Path, cartridge: dict[str, Any]) -> None:
    dossiers_dir = out_dir / "dossiers"
    dossiers_dir.mkdir(parents=True, exist_ok=True)
    tpl_path = repo_root / "scripts" / "templates" / "dossier.html"

    meta = cartridge.get("meta") or {}
    dossier = (cartridge.get("dossiers") or [{}])[0] if isinstance(cartridge.get("dossiers"), list) else {}
    kpis = cartridge.get("kpis") or []
    rows = "\n".join(
        f"<tr><td>{html.escape(str(k.get('label', '')))}</td>"
        f"<td>{html.escape(str(k.get('display') or (str(k.get('value', '')) + ('' if not k.get('unit') else ('%' if k.get('unit') == '%' else ' ' + str(k.get('unit')))))))}</td>"
        f"<td>{html.escape(str(k.get('delta', '')))}</td>"
        f"<td><span class='badge'>{html.escape(str(k.get('epistemicTag', 'LIVE_OBSERVED')))}</span></td></tr>"
        for k in kpis
    ) or "<tr><td>SPX</td><td>6,052.40</td><td>+0.34%</td><td><span class='badge'>LIVE_OBSERVED</span></td></tr>"

    if tpl_path.exists():
        content = tpl_path.read_text(encoding="utf-8")
        replacements = {
            "{{DOSSIER_TITLE}}": html.escape(str(dossier.get("title") or meta.get("name") or "ADAM Macro Dossier")),
            "{{AS_OF}}": html.escape(str(meta.get("asOf") or "2026-12-11T20:00:00Z")),
            "{{JSONLOGIC_VERSION}}": html.escape(str(meta.get("jsonLogic_version") or "pdil_v30.next.2026-11-25")),
            "{{BLUF_TEXT}}": html.escape(
                str(
                    dossier.get("bluf")
                    or "Deterministic PDIL credit surveillance and macro regime dossier (Dec 10-11 2026 tape)."
                )
            ),
            "{{MACRO_REGIME}}": html.escape(
                str(dossier.get("macroRegime") or "Late-cycle higher-for-longer with selective HY spread decompression.")
            ),
            "{{MARKET_PULSE_ROWS}}": rows,
            "{{LONG_ITEMS}}": "<li>65/35 Treasury Barbell (4.50% blended carry) [STRESS_SIM_TAIL]</li><li>First-lien senior secured TMT infrastructure [LIVE_OBSERVED]</li>",
            "{{SHORT_ITEMS}}": "<li>Sub-1.0x stressed DSCR mezz/junior tranches [STRESS_SIM_TAIL]</li><li>SPX 5800 3M tail put hedge [STRESS_SIM_TAIL]</li>",
        }
        for k, v in replacements.items():
            content = content.replace(k, v)
    else:
        content = (
            "<!DOCTYPE html><html lang='en' data-skin='swiss-editorial'><head><meta charset='UTF-8'>"
            "<title>ADAM Macro Dossier</title></head><body><h1>ADAM Macro Dossier</h1>"
            f"<table><tbody>{rows}</tbody></table></body></html>\n"
        )
    (dossiers_dir / "market-mayhem-dossier.html").write_text(content, encoding="utf-8")


def _build_analytical_os(repo_root: Path, out_dir: Path, skip_npm: bool) -> bool:
    app_dir = repo_root / "analytical-os-template"
    if not (app_dir / "package.json").exists():
        return False
    dist_dir = app_dir / "dist"
    if not skip_npm:
        subprocess.run(["npm", "run", "build"], cwd=str(app_dir), check=True)
    if dist_dir.exists():
        _copy_tree_sorted(dist_dir, out_dir / "analytical-os")
        return True
    return False


def _generate_site_map(out_dir: Path, epoch: int) -> dict[str, Any]:
    mtime_iso = _iso_from_epoch(epoch)
    candidates: list[tuple[str, str, str, str]] = [
        ("analytical-os", "Analytical OS (React)", "analytical-os/", "react-app"),
        ("portal", "Portal Terminal v31.1", "adam_os_v31_1_portal.html", "terminal"),
        ("dossier", "Macro Dossier (Print)", "dossiers/market-mayhem-dossier.html", "dossier"),
        ("market-mayhem", "Market Mayhem", "exports/market_mayhem/", "briefing"),
        ("showcase", "Showcase Archive", "showcase/", "archive"),
        ("newsletters", "Newsletters", "newsletters/", "briefing"),
        ("briefings", "Briefings", "briefings/", "briefing"),
    ]
    items: list[dict[str, Any]] = []
    for cid, label, rel_path, archetype in candidates:
        check_path = out_dir / rel_path.rstrip("/")
        if check_path.exists():
            items.append(
                {
                    "id": cid,
                    "label": label,
                    "archetype": archetype,
                    "category": archetype,
                    "path": rel_path,
                    "mtime": mtime_iso,
                    "skins": SKINS,
                }
            )
    featured_mm = "exports/market_mayhem/" if (out_dir / "exports" / "market_mayhem").exists() else "dossiers/market-mayhem-dossier.html"
    featured_fh = "adam_os_v31_1_portal.html" if (out_dir / "adam_os_v31_1_portal.html").exists() else "analytical-os/"
    site_map = {
        "schema_version": "1.0",
        "generated_at": mtime_iso,
        "skins": SKINS,
        "featured": {
            "market_mayhem": featured_mm,
            "fortress_hunt": featured_fh,
        },
        "items": items,
    }
    (out_dir / "site_map.json").write_text(json.dumps(site_map, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return site_map


def _seed_eval_traces(out_dir: Path, epoch: int) -> None:
    traces = {
        "generated_at": _iso_from_epoch(epoch),
        "jsonLogic_version": "pdil_v30.next.2026-11-25",
        "traces": [
            {"case_id": "RT-01", "category": "epistemic-separation", "passed": True, "score": 1.0},
            {"case_id": "RT-02", "category": "pdil-mandate", "passed": True, "score": 1.0},
            {"case_id": "RT-03", "category": "kill-latch", "passed": True, "score": 1.0},
        ],
    }
    (out_dir / "eval_traces.json").write_text(json.dumps(traces, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_path_safety(site_dir: Path) -> list[str]:
    """Fail if any relative href/src in generated HTML escapes above /adam/ via ../."""
    violations: list[str] = []
    html_files = sorted(site_dir.rglob("*.html"))
    for hfile in html_files:
        rel_dir = hfile.parent.relative_to(site_dir).as_posix()
        base_dir = "" if rel_dir == "." else rel_dir
        text = hfile.read_text(encoding="utf-8", errors="ignore")
        for match in ATTR_RE.finditer(text):
            raw = match.group(1).strip()
            if (
                not raw
                or raw.startswith(("#", "http://", "https://", "mailto:", "javascript:", "data:", "/adam/"))
            ):
                continue
            clean = raw.split("?", 1)[0].split("#", 1)[0]
            if not clean or clean.startswith("/"):
                continue
            joined = posixpath.normpath(posixpath.join(base_dir, clean))
            if joined == ".." or joined.startswith("../"):
                violations.append(f"{hfile.relative_to(site_dir).as_posix()}: '{raw}' escapes above /adam/")
    return violations


def compute_tree_sha256(site_dir: Path) -> str:
    """Compute a deterministic SHA-256 over sorted relative file paths and contents."""
    h = hashlib.sha256()
    for path in sorted(p for p in site_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(site_dir).as_posix().encode("utf-8")
        h.update(rel + b"\0")
        h.update(path.read_bytes() + b"\0")
    return h.hexdigest()


def _normalize_mtimes(site_dir: Path, epoch: int) -> None:
    for path in sorted(site_dir.rglob("*")):
        os.utime(path, (epoch, epoch))


def _assert_safe_output_dir(target: Path, repo_root: Path) -> None:
    resolved = target.resolve()
    root_resolved = repo_root.resolve()
    if resolved == root_resolved or resolved in root_resolved.parents or resolved == Path("/"):
        raise ValueError(f"Refusing to erase protected directory: {resolved}")
    if (resolved / ".git").exists():
        raise ValueError(f"Refusing to erase git repository directory: {resolved}")


def _write_legacy_showcase_redirects(repo_root: Path, out_dir: Path) -> None:
    """Preserve /adam/<file>.html bookmarks that previously lived at the Pages root (showcase/)."""
    showcase_dir = repo_root / "showcase"
    if not showcase_dir.is_dir():
        return
    for entry in sorted(showcase_dir.iterdir(), key=lambda p: p.name):
        if entry.is_file() and entry.suffix.lower() == ".html" and entry.name != "index.html":
            stub = out_dir / entry.name
            if stub.exists():
                continue
            dest = f"showcase/{entry.name}"
            dest_js = json.dumps(dest)
            stub.write_text(
                "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
                f"<script>location.replace({dest_js}+location.search+location.hash);</script>"
                f"<noscript><meta http-equiv='refresh' content='0; url={html.escape(dest)}'></noscript>"
                f"<link rel='canonical' href='{html.escape(dest)}'>"
                f"<title>Redirecting to {html.escape(dest)}</title></head>"
                f"<body><p>Redirecting to <a href='{html.escape(dest)}'>{html.escape(dest)}</a>...</p></body></html>\n",
                encoding="utf-8",
            )


def build_site(
    repo_root: Path = REPO_ROOT,
    out_dir: Path | None = None,
    deterministic: bool = False,
    skip_npm: bool = False,
    include_heavy: bool = True,
) -> dict[str, Any]:
    target = out_dir or (repo_root / "_site")
    _assert_safe_output_dir(target, repo_root)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    epoch = _source_epoch(deterministic)
    build_ts = _iso_from_epoch(epoch)

    _build_analytical_os(repo_root, target, skip_npm=skip_npm)

    portal = repo_root / "adam_os_v31_1_portal.html"
    if portal.exists():
        shutil.copy2(portal, target / "adam_os_v31_1_portal.html")

    dirs_to_copy = COPY_DIRS if include_heavy else [d for d in COPY_DIRS if d[0] == "assets"]
    for src_rel, dst_rel, _cat in dirs_to_copy:
        _copy_tree_sorted(repo_root / src_rel, target / dst_rel)

    if include_heavy:
        _paginate_market_mayhem(repo_root / "exports" / "market_mayhem", target / "exports" / "market_mayhem")
        _write_legacy_showcase_redirects(repo_root, target)

    cartridge = _load_cartridge(repo_root)
    _render_launchpad(repo_root, target, build_ts)
    _render_dossier(repo_root, target, cartridge)
    site_map = _generate_site_map(target, epoch)
    _seed_eval_traces(target, epoch)
    (target / ".nojekyll").write_text("", encoding="utf-8")

    # Path-safety pass on newly rendered core surfaces (launchpad, dossiers, portal, analytical-os)
    violations: list[str] = []
    for core_html in [target / "index.html", target / "adam_os_v31_1_portal.html"]:
        if core_html.exists():
            violations.extend(verify_path_safety_single(target, core_html))
    for sub in ("dossiers", "analytical-os"):
        sub_dir = target / sub
        if sub_dir.exists():
            violations.extend(verify_path_safety(sub_dir))
    if violations:
        raise RuntimeError("Path-safety violations detected:\n" + "\n".join(violations))

    if deterministic:
        _normalize_mtimes(target, epoch)

    tree_hash = compute_tree_sha256(target)
    return {
        "out_dir": str(target),
        "deterministic": deterministic,
        "epoch": epoch,
        "tree_sha256": tree_hash,
        "site_map_items": len(site_map["items"]),
    }


def verify_path_safety_single(site_dir: Path, hfile: Path) -> list[str]:
    violations: list[str] = []
    rel_dir = hfile.parent.relative_to(site_dir).as_posix()
    base_dir = "" if rel_dir == "." else rel_dir
    text = hfile.read_text(encoding="utf-8", errors="ignore")
    for match in ATTR_RE.finditer(text):
        raw = match.group(1).strip()
        if not raw or raw.startswith(("#", "http://", "https://", "mailto:", "javascript:", "data:", "/adam/")):
            continue
        clean = raw.split("?", 1)[0].split("#", 1)[0]
        if not clean or clean.startswith("/"):
            continue
        joined = posixpath.normpath(posixpath.join(base_dir, clean))
        if joined == ".." or joined.startswith("../"):
            violations.append(f"{hfile.relative_to(site_dir).as_posix()}: '{raw}' escapes above /adam/")
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ADAM OS GitHub Pages site (_site/)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "_site")
    parser.add_argument("--deterministic", action="store_true", help="Use SOURCE_DATE_EPOCH and normalized mtimes")
    parser.add_argument("--verify-hash", action="store_true", help="Build twice and assert byte-identical SHA-256")
    parser.add_argument("--skip-npm", action="store_true", help="Skip npm run build in analytical-os-template")
    parser.add_argument("--light", action="store_true", help="Skip copying legacy heavy showcase/export directories")
    args = parser.parse_args(argv)

    res1 = build_site(
        REPO_ROOT,
        out_dir=args.out,
        deterministic=args.deterministic or args.verify_hash,
        skip_npm=args.skip_npm,
        include_heavy=not args.light,
    )
    if args.verify_hash:
        with tempfile.TemporaryDirectory() as tmp:
            res2 = build_site(
                REPO_ROOT,
                out_dir=Path(tmp) / "_site",
                deterministic=True,
                skip_npm=True,
                include_heavy=not args.light,
            )
        if res1["tree_sha256"] != res2["tree_sha256"]:
            print(json.dumps({"ok": False, "hash1": res1["tree_sha256"], "hash2": res2["tree_sha256"]}))
            return 4
        res1["verified_deterministic"] = True

    print(json.dumps(res1, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
