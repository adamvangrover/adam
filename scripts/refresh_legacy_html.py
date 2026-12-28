#!/usr/bin/env python3
"""PR-06: Tier A legacy HTML refresh (strict allowlist <= 15 active pages).

Replaces external CDN dependencies with local ``shared/ui/`` design tokens,
converts ASCII/Markdown table dumps into responsive semantic tables with
tabular numerals, and converts ASCII flowboxes into accessible inline SVGs
(``role="img"``, ``aria-label``) while preserving original text and timestamps.

Usage:
    python3 scripts/refresh_legacy_html.py --apply
    python3 scripts/refresh_legacy_html.py --check
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.ui.svg_library import render_flow_diagram  # noqa: E402

# Strict Tier A allowlist (<= 15 active user-facing HTML pages from site_map.json).
# Explicitly excludes archive/, docs/, exports/, core/, and PR-04/05/07 lanes.
TIER_A_ALLOWLIST: tuple[str, ...] = (
    "briefings/fortress_hunt.html",
    "briefings/fortress_hunt_20260828.html",
    "briefings/fortress_hunt_20261027.html",
    "index_v30_1.html",
)

FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "archive/",
    "docs/",
    "exports/",
    "core/",
    "public/market-mayhem/",
    "market-mayhem/",
    "newsletters/",
    "showcase/",
    "public/fortress-hunt/",
    "public/outlook-2027/",
    "apps/studio/",
    "data/terminal/",
)

CDN_TAG_RE = re.compile(
    r"""<(?:script|link)\b[^>]*?\b(?:src|href)=["']https?://(?:cdn\.tailwindcss\.com|cdnjs\.cloudflare\.com|unpkg\.com|fonts\.googleapis\.com|fonts\.gstatic\.com|cdn\.jsdelivr\.net)[^"']*["'][^>]*>(?:</script>)?\s*""",
    re.IGNORECASE,
)

REFRESH_START = "<!-- ADAM:LEGACY-REFRESH:START -->"
REFRESH_END = "<!-- ADAM:LEGACY-REFRESH:END -->"
NUMERIC_CELL_RE = re.compile(r"^[\s$€£¥+-]*\d[\d,._]*(?:%|bps|x|M|B|K)?\s*$", re.IGNORECASE)


def _validate_allowlist() -> None:
    if len(TIER_A_ALLOWLIST) > 15:
        raise ValueError(f"Tier A allowlist exceeds 15 pages ({len(TIER_A_ALLOWLIST)})")
    for rel in TIER_A_ALLOWLIST:
        if any(rel.startswith(p) for p in FORBIDDEN_PREFIXES) or rel == "adam_os_v31_1_portal.html":
            raise ValueError(f"Allowlist entry violates lane guardrails: {rel}")


def markdown_table_to_semantic_html(block: str, caption: str = "Data Table") -> str:
    """Convert a Markdown pipe table string into a responsive semantic HTML table."""
    lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
    if len(lines) < 2 or "|" not in lines[0]:
        return f"<pre>{html.escape(block)}</pre>"

    def _split_row(line: str) -> list[str]:
        parts = [c.strip() for c in line.strip("|").split("|")]
        return parts

    headers = _split_row(lines[0])
    start_idx = 2 if re.fullmatch(r"[\s|:-]+", lines[1]) else 1
    body_rows = [_split_row(ln) for ln in lines[start_idx:] if "|" in ln]

    th_html = "".join(f'<th scope="col">{html.escape(h)}</th>' for h in headers)
    tr_html = []
    for row in body_rows:
        cells = []
        for cell in row:
            cls = ' class="num" style="font-variant-numeric:tabular-nums;text-align:right;"' if NUMERIC_CELL_RE.match(cell) else ""
            cells.append(f"<td{cls}>{html.escape(cell)}</td>")
        tr_html.append(f"<tr>{''.join(cells)}</tr>")

    return (
        '<div class="adam-table-wrap" style="overflow-x:auto;">'
        '<table class="adam-table" data-editorial-tag="[REFRESHED]">'
        f"<caption>{html.escape(caption)}</caption>"
        f"<thead><tr>{th_html}</tr></thead>"
        f"<tbody>{''.join(tr_html)}</tbody>"
        "</table></div>"
    )


def ascii_flowbox_to_svg(block: str, label: str = "System flow diagram") -> str:
    """Convert an ASCII flowbox string (e.g. ``[Ingest] -> [Score] -> [Emit]``) into an accessible inline SVG."""
    tokens = [t.strip(" []|+-\t\n") for t in re.split(r"-+>|=>|→", block) if t.strip(" []|+-\t\n")]
    if not tokens:
        tokens = ["Input", "Process", "Output"]
    return render_flow_diagram(tokens, title=label)


def _convert_pre_blocks(text: str) -> str:
    """Upgrade Markdown table or ASCII flowbox <pre> blocks in place while preserving other <pre> blocks."""
    def _repl(match: re.Match[str]) -> str:
        inner = match.group(1)
        unescaped = html.unescape(inner).strip()
        lines = [ln.strip() for ln in unescaped.splitlines() if ln.strip()]
        if len(lines) >= 2 and lines[0].count("|") >= 2 and re.fullmatch(r"[\s|:-]+", lines[1]):
            return markdown_table_to_semantic_html(unescaped)
        if len(lines) <= 4 and ("->" in unescaped or "→" in unescaped) and "[" in unescaped and "]" in unescaped:
            return ascii_flowbox_to_svg(unescaped)
        return match.group(0)

    return re.sub(r"<pre\b[^>]*>(.*?)</pre>", _repl, text, flags=re.IGNORECASE | re.DOTALL)


def _build_refresh_head(rel_path: str) -> str:
    depth = len(Path(rel_path).parts) - 1
    up = "../" * depth
    return (
        f"{REFRESH_START}\n"
        f'<link rel="stylesheet" href="{up}shared/ui/adam_tokens.css" data-editorial-tag="[REFRESHED]">\n'
        f'<link rel="stylesheet" href="{up}shared/ui/adam_print.css" media="print">\n'
        f'<script src="{up}shared/ui/adam_shell.js" defer></script>\n'
        f"{REFRESH_END}"
    )


def refresh_html_content(text: str, rel_path: str) -> str:
    """Strip external CDN tags, inject local shared/ui tokens, and upgrade ASCII/MD blocks."""
    cleaned = CDN_TAG_RE.sub("", text)
    cleaned = _convert_pre_blocks(cleaned)
    head_block = _build_refresh_head(rel_path)

    if REFRESH_START in cleaned and REFRESH_END in cleaned:
        pattern = re.compile(re.escape(REFRESH_START) + r".*?" + re.escape(REFRESH_END), re.DOTALL)
        cleaned = pattern.sub(head_block, cleaned, count=1)
    elif "</head>" in cleaned.lower():
        idx = cleaned.lower().index("</head>")
        cleaned = cleaned[:idx] + head_block + "\n" + cleaned[idx:]
    else:
        cleaned = head_block + "\n" + cleaned

    return cleaned


def apply_refresh(repo: Path = REPO_ROOT) -> list[str]:
    _validate_allowlist()
    updated: list[str] = []
    for rel in TIER_A_ALLOWLIST:
        path = repo / rel
        if not path.is_file():
            continue
        original = path.read_text(encoding="utf-8", errors="replace")
        refreshed = refresh_html_content(original, rel)
        if refreshed != original:
            path.write_text(refreshed, encoding="utf-8")
            updated.append(rel)
    return updated


def check_refresh(repo: Path = REPO_ROOT) -> list[str]:
    _validate_allowlist()
    errors: list[str] = []
    for rel in TIER_A_ALLOWLIST:
        path = repo / rel
        if not path.is_file():
            errors.append(f"Allowlisted file missing: {rel}")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if CDN_TAG_RE.search(text):
            errors.append(f"External CDN tag remains in {rel}")
        if "shared/ui/adam_tokens.css" not in text:
            errors.append(f"Missing shared/ui/adam_tokens.css in {rel}")
        if 'data-editorial-tag="[REFRESHED]"' not in text:
            errors.append(f'Missing data-editorial-tag="[REFRESHED]" in {rel}')
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tier A legacy HTML refresh (strict allowlist <= 15 pages).")
    parser.add_argument("--apply", action="store_true", help="Refresh allowlisted legacy HTML pages in place.")
    parser.add_argument("--check", action="store_true", help="Verify allowlisted legacy HTML pages pass hygiene checks.")
    args = parser.parse_args(argv)

    if not args.apply and not args.check:
        args.check = True

    if args.apply:
        changed = apply_refresh(REPO_ROOT)
        print(f"PASS: refreshed {len(changed)} Tier A legacy HTML page(s): {changed}")

    if args.check:
        errors = check_refresh(REPO_ROOT)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(f"PASS: verified {len(TIER_A_ALLOWLIST)} Tier A legacy HTML page(s) (zero broken CDNs, shared/ui tokens active).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
