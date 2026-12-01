"""Escape dynamic HTML in the Adam Daily pages (showcase/data/adam_daily/**/*.html).

Idempotent rewrite, re-run after adding a page:
* inserts the shared kit (``<!-- adam-kit -->`` block) so pages can call ``AdamKit.esc``;
* wraps simple ``${name}`` / ``${obj.field}`` interpolations inside ``.innerHTML = `...` `` /
  ``+= `...` `` template literals with ``AdamKit.esc(...)`` (names that carry pre-built markup, e.g.
  ``rowsHtml``, or variables holding an HTML literal, rendered Markdown or a ``.map`` of HTML, are left alone);
* escapes the same way inside nested literals (``${xs.map(x => `<b>${x}</b>`)}``) and in the literals that
  build those markup variables, so markup left unescaped at the sink never carries raw data;
* renders Markdown through ``AdamKit.markdown(...)`` (raw HTML escaped, fences kept) and writes raw LLM
  ``response`` strings as text.

    python scripts/harden_adam_daily.py [--check]
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / "showcase" / "data" / "adam_daily"
KIT = ROOT / "showcase" / "kit"
_SINK_RE = re.compile(r"\.innerHTML\s*\+?=\s*`")
_SIMPLE_RE = re.compile(r"^\s*[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*|\[\d+\])*\s*$")
_MARKUP_RE = re.compile(r"html|svg|icon|badge|rows?$|cells|markup|tpl|template|spark|bars?$", re.IGNORECASE)
_MARKED_RE = re.compile(r"marked\.parse\(AdamKit\.esc\(([^()]*(?:\([^()]*\))?[^()]*)\)\)|marked\.parse\(")
_MARKUP_ASSIGN_RE = re.compile(r"\b([A-Za-z_$][\w$]*)\s*\+?=\s*(?:[^;`'\"]*\?\s*)?[`'\"]\s*<")
_RENDERED_RE = re.compile(r"\b([A-Za-z_$][\w$]*)\s*=\s*(?:AdamKit\.markdown|marked\.parse|DOMPurify\.sanitize)\(")
_MAP_ASSIGN_RE = re.compile(r"\b([A-Za-z_$][\w$]*)\s*=\s*[^;\n]*?\.map\(")
_TAG_REWRITE_RE = re.compile(r"\b(?:let|const|var)\s+([A-Za-z_$][\w$]*)\s*=\s*[\w$.]+\s*\.replace\(/(?:<|class=|style=)")
_RESPONSE_RE = re.compile(r"\.innerHTML\s*=\s*response\s*;")


def _literal_end(text: str, start: int) -> tuple[int, list[tuple[int, int]]]:
    """Index of the closing backtick of the literal opened at ``start`` and its top-level ``${}`` spans."""
    i, spans = start + 1, []
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "`":
            return i, spans
        if text.startswith("${", i):
            depth, j = 1, i + 2
            while j < len(text) and depth:
                if text[j] == "`":
                    j = _literal_end(text, j)[0]
                elif text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                j += 1
            spans.append((i + 2, j - 1))
            i = j
            continue
        i += 1
    return len(text), spans


def _markup_vars(text: str) -> set[str]:
    """Variables holding pre-built markup: assigned an HTML literal, rendered Markdown, a ``.replace(/<tag.../)`` rewrite, or a ``.map`` of HTML."""
    names = set(_MARKUP_ASSIGN_RE.findall(text)) | set(_RENDERED_RE.findall(text)) | set(_TAG_REWRITE_RE.findall(text))
    for m in _MAP_ASSIGN_RE.finditer(text):
        end = text.find(".join(", m.end())
        if end != -1 and end - m.end() < 2000 and re.search(r"[`'\"]\s*<", text[m.end():end]):
            names.add(m.group(1))
    return names


def _is_data(expr: str, markup: set[str]) -> bool:
    return bool(_SIMPLE_RE.match(expr)) and not _MARKUP_RE.search(expr) and expr.strip() not in markup


def unescaped_interpolations(text: str) -> list[str]:
    """Simple interpolations inside innerHTML literals that are not wrapped in AdamKit.esc."""
    out, markup = [], _markup_vars(text)
    for m in _SINK_RE.finditer(text):
        _, spans = _literal_end(text, m.end() - 1)
        out += [text[a:b].strip() for a, b in spans if _is_data(text[a:b], markup)]
    return out


_TAGGED_RE = re.compile(r"(?:AdamKit|K)\.html\s*$")


def _escape_literal(text: str, start: int, markup: set[str]) -> tuple[str, int]:
    """The literal opened at ``start`` with its data interpolations escaped (nested literals too)."""
    end, spans = _literal_end(text, start)
    out, last = [], start
    for a, b in spans:
        expr = text[a:b]
        out.append(text[last:a])
        out.append(f"AdamKit.esc({expr.strip()})" if _is_data(expr, markup) else _escape_nested(expr, markup))
        last = b
    out.append(text[last:end + 1])
    return "".join(out), end


def _escape_nested(expr: str, markup: set[str]) -> str:
    """Escape every untagged template literal inside ``expr`` (e.g. ``items.map(i => `<b>${i}</b>`)``)."""
    out, last, i = [], 0, 0
    while (i := expr.find("`", i)) != -1:
        lit, end = _escape_literal(expr, i, markup)
        if not _TAGGED_RE.search(expr[:i]):
            out += [expr[last:i], lit]
            last = end + 1
        i = end + 1
    return "".join(out) + expr[last:]


def _html_literal_starts(text: str) -> list[int]:
    """Openings of literals that reach the DOM: innerHTML sinks, markup-variable assignments, ``.map`` bodies."""
    starts = [m.end() - 1 for m in _SINK_RE.finditer(text)]
    for m in _MARKUP_ASSIGN_RE.finditer(text):
        quote = m.start() + len(m.group(0).rstrip("<").rstrip()) - 1
        if text[quote] == "`":
            starts.append(quote)
    for m in _MAP_ASSIGN_RE.finditer(text):
        end = text.find(".join(", m.end())
        if end != -1 and end - m.end() < 2000:
            ticks = [i for i in range(m.end(), end) if text[i] == "`"][:1]
            starts += [i for i in ticks if text[i + 1:].lstrip().startswith("<")]
    return sorted(set(starts))


def harden(text: str, kit_href: str) -> str:
    markup = _markup_vars(text)
    for name in markup:
        text = text.replace("${AdamKit.esc(" + name + ")}", "${" + name + "}")
    pieces, last = [], 0
    for start in _html_literal_starts(text):
        if start < last:
            continue
        lit, end = _escape_literal(text, start, markup)
        pieces += [text[last:start], lit]
        last = end + 1
    text = "".join(pieces) + text[last:]
    text = _MARKED_RE.sub(lambda m: f"AdamKit.markdown({m.group(1)})" if m.group(1) is not None else "AdamKit.markdown(", text)
    text = _RESPONSE_RE.sub(".textContent = response;", text)
    if "<!-- adam-kit -->" not in text and "</head>" in text:
        block = (f'<!-- adam-kit -->\n<link rel="stylesheet" href="{kit_href}/adam-kit.css">\n'
                 f'<script src="{kit_href}/adam-kit.js"></script>\n<!-- /adam-kit -->\n')
        text = text.replace("</head>", block + "</head>", 1)
    return text


def pages() -> list[Path]:
    return sorted(DAILY.rglob("*.html"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if any page would change")
    args = ap.parse_args()
    changed = []
    for page in pages():
        text = page.read_text(encoding="utf-8")
        new = harden(text, Path(os.path.relpath(KIT, page.parent)).as_posix())
        if new != text:
            changed.append(page.relative_to(ROOT).as_posix())
            if not args.check:
                page.write_text(new, encoding="utf-8")
    print(f"{'would update' if args.check else 'updated'} {len(changed)} of {len(pages())} pages")
    return int(args.check and bool(changed))


if __name__ == "__main__":
    sys.exit(main())
