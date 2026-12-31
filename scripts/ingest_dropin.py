#!/usr/bin/env python3
"""Manual Root Drop-In Publishing & Multi-Format Ingest Pipeline (ADAM OS v30.next).

Accepts standalone deliverables dropped into the repository root (or an optional
``dropin/`` folder):
  - ``.html``       Standalone Sovereign HTML terminal (validated via stdlib ``html.parser``)
  - ``.json``       AFOS bitemporal data shard (validated & registered in ``workstation/shards/``)
  - ``.md``/``.txt`` Markdown or plain-text briefing/note (auto-wrapped in 6-skin HTML + raw download)
  - ``.docx``       Word document (stdlib ``zipfile`` + XML preview + original ``.docx`` download)
  - ``.csv``/``.xlsx`` Spreadsheet model (stdlib table preview + original file download)
  - ``.pptx``       Presentation deck (stdlib slide-text preview + original ``.pptx`` download)
  - ``.pdf``        PDF report (magic-byte verified, embedded viewer + download)
  - ``.webp``/``.png``/``.jpg``/``.jpeg``/``.svg`` Visual asset (archived to ``assets/media/`` + manifest)

Pure Python 3 standard library only (zero external dependencies).

Exit codes:
    0 PASS  Validated, sealed, archived, registered, and built cleanly.
    2 HOLD  Kill latch active (``.adam_halt`` / ``ADAM_HALT_FILE``) or no drop-in files found.
    4 FAIL  Safety, schema, path-confinement, or Pages build violation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

PASS, HOLD, FAIL = 0, 2, 4
VALID_CADENCES = ("daily", "weekly", "quarterly")
CANONICAL_EPISTEMIC_TAGS = ("LIVE_OBSERVED", "STRESS_SIM_TAIL", "FEED_REQ", "API_HYDRATE")
ALLOWED_EDITORIAL_TAGS = (
    "[OBSERVED]",
    "[CALCULATED]",
    "[MODEL EST.]",
    "[PENDING]",
    "[REJECTED]",
    "[REFRESHED]",
    "[REWRITTEN]",
    "[ERRATA]",
    "[ARCHIVED]",
    "[STALE-DATA]",
    "[CONNECTED]",
    "[EDITORIAL]",
)

SUPPORTED_DOCUMENT_EXTS = frozenset({".md", ".txt", ".docx", ".csv", ".xlsx", ".pptx", ".pdf"})
SUPPORTED_IMAGE_EXTS = frozenset({".webp", ".png", ".jpg", ".jpeg", ".svg"})
ALL_SUPPORTED_EXTS = frozenset({".html", ".json"}) | SUPPORTED_DOCUMENT_EXTS | SUPPORTED_IMAGE_EXTS
MAX_ZIP_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MB zip-bomb guard for OOXML

# Canonical root files that must never be swept as drop-ins when scanning repo root
PROTECTED_ROOT_FILES = frozenset(
    {
        "adam.manifest.json",
        "machine_index.json",
        "package.json",
        "package-lock.json",
        "mcp.json",
        "tsconfig.json",
        "index.html",
        "index_v30_1.html",
        "adam_os_v31_1_portal.html",
        "404.html",
        "README.md",
        "LLM_README.md",
        "AGENTS.md",
        "CONSTITUTION.md",
        "AGENT_CATALOG.md",
        "CLAUDE.md",
        "GEMINI.md",
        "MEMORY.md",
        "REPO_MAP.md",
        "CHANGELOG.md",
        "SECURITY.md",
        "CONTRIBUTING.md",
        "CODE_OF_CONDUCT.md",
        "EXPERIENCE.md",
        "VERSIONING.md",
        "README_EXTENSIONS.md",
        "ROADMAP_AGENTS_EXPANSION.md",
        "UI-Mockups.md",
        "backlog.md",
        "report.md",
        "test_plan.md",
        "Architectural_Changelog.md",
        "Architectural_Review_Refined.md",
        "ADAM_NEUTRALITY_V2.4.MD",
        "llms.txt",
        "llms-full.txt",
        "requirements-ci.txt",
    }
)

FORBIDDEN_HTML_TAGS = frozenset({"iframe", "object", "embed", "applet", "base", "frameset", "frame"})
FORBIDDEN_SVG_TAGS = frozenset({"script", "foreignobject", "iframe", "object", "embed"})
DANGEROUS_URI_PREFIXES = ("javascript:", "vbscript:", "data:text/html")
UNSAFE_JS_PATTERNS = (
    ("eval(", "unsafe dynamic eval() call in inline script"),
    ("new Function(", "unsafe dynamic Function() constructor in inline script"),
    ("document.write(", "unsafe document.write() call in inline script"),
)
ISO_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2}))?$")


def compute_parity_digests(raw_bytes: bytes) -> tuple[str, str]:
    """Return ``(posix_sha256, afos_parity_sha256)`` for ``raw_bytes``.

    For binary files that are not UTF-8 text, ``afos_parity_sha256`` equals ``posix_sha256``.
    """
    posix_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        normalized = raw_bytes.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").strip()
        afos_sha = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    except UnicodeDecodeError:
        afos_sha = posix_sha
    return posix_sha, afos_sha


def _check_kill_latch(repo: Path) -> Path | None:
    env_halt = os.environ.get("ADAM_HALT_FILE", "").strip()
    halt_path = Path(env_halt) if env_halt else (repo / ".adam_halt")
    return halt_path if halt_path.exists() else None


def resolve_confined_path(repo: Path, raw_path: str | Path) -> Path:
    """Resolve ``raw_path`` strictly inside ``repo``; raise ValueError on traversal or escape."""
    raw_str = str(raw_path)
    if not raw_str or "\x00" in raw_str:
        raise ValueError(f"Invalid path: {raw_path!r}")
    p = Path(raw_str)
    if ".." in p.parts:
        raise ValueError(f"Path traversal forbidden: {raw_path!r}")
    repo_r = repo.resolve()
    candidate = (p if p.is_absolute() else (repo_r / p)).resolve()
    if not candidate.is_relative_to(repo_r):
        raise ValueError(f"Path escapes repository root: {raw_path!r}")
    return candidate


def slugify(name: str) -> str:
    """Convert a filename stem into a deterministic lowercase publication slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
    if not cleaned:
        raise ValueError(f"Cannot derive valid slug from {name!r}")
    return cleaned


class _HtmlSafetyInspector(HTMLParser):
    """Stdlib HTMLParser safety validator (no regex-based HTML/script stripping)."""

    def __init__(self, *, svg_mode: bool = False) -> None:
        super().__init__(convert_charrefs=True)
        self.svg_mode = svg_mode
        self.errors: list[str] = []
        self.title_parts: list[str] = []
        self.has_main: bool = False
        self.has_jsonld: bool = False
        self.has_svg_root: bool = False
        self.editorial_tag: str | None = None
        self.canonical_tag: str | None = None
        self._in_title: bool = False
        self._in_script: bool = False
        self._script_type: str = ""
        self._script_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if self.svg_mode:
            if t == "svg":
                self.has_svg_root = True
            if t in FORBIDDEN_SVG_TAGS:
                self.errors.append(f"Forbidden SVG tag <{t}> detected")
        elif t in FORBIDDEN_HTML_TAGS:
            self.errors.append(f"Forbidden HTML tag <{t}> detected")

        if t == "main" or attr_map.get("role", "").lower() == "main":
            self.has_main = True

        if t == "title":
            self._in_title = True

        for attr_name, attr_val in attr_map.items():
            if attr_name.startswith("on"):
                self.errors.append(f"Inline event handler attribute '{attr_name}' forbidden on <{t}>")
            if attr_name in ("href", "xlink:href", "src", "action", "formaction"):
                v_low = attr_val.strip().lower()
                if any(v_low.startswith(pref) for pref in DANGEROUS_URI_PREFIXES):
                    self.errors.append(f"Dangerous URI scheme in {attr_name}='{attr_val[:40]}' on <{t}>")
            if attr_name == "data-afos-tag" and attr_val.strip():
                val = attr_val.strip()
                if val not in CANONICAL_EPISTEMIC_TAGS:
                    self.errors.append(
                        f"Invalid canonical data-afos-tag={val!r}; expected one of {CANONICAL_EPISTEMIC_TAGS}"
                    )
                elif self.canonical_tag is None:
                    self.canonical_tag = val
            if attr_name == "data-editorial-tag" and attr_val.strip() and self.editorial_tag is None:
                self.editorial_tag = attr_val.strip()

        if t == "script" and not self.svg_mode:
            src = attr_map.get("src", "").strip().lower()
            if src.startswith(("http://", "https://", "//")):
                self.errors.append(f"External script dependency forbidden in standalone drop-in: {src[:60]}")
            self._in_script = True
            self._script_type = attr_map.get("type", "").strip().lower()
            self._script_buf = []
            if self._script_type == "application/ld+json":
                self.has_jsonld = True

        if t == "link":
            href = attr_map.get("href", "").strip().lower()
            rel = attr_map.get("rel", "").strip().lower()
            if rel == "stylesheet" and href.startswith(("http://", "https://", "//")):
                self.errors.append(f"External stylesheet forbidden in standalone drop-in: {href[:60]}")

        if t == "form":
            action = attr_map.get("action", "").strip().lower()
            if action.startswith(("http://", "https://", "//")):
                self.errors.append(f"External form submission action forbidden: {action[:60]}")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        elif t == "script" and self._in_script:
            body = "".join(self._script_buf)
            if self._script_type in ("", "text/javascript", "application/javascript", "module"):
                for needle, reason in UNSAFE_JS_PATTERNS:
                    if needle in body:
                        self.errors.append(reason)
            elif self._script_type in ("application/json", "application/ld+json"):
                try:
                    json.loads(body)
                except json.JSONDecodeError as exc:
                    self.errors.append(f"Malformed JSON in <script type='{self._script_type}'>: {exc}")
            self._in_script = False
            self._script_type = ""
            self._script_buf = []

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._in_script:
            self._script_buf.append(data)


def validate_html_safety(html_text: str) -> tuple[list[str], dict[str, Any]]:
    """Validate standalone HTML via stdlib ``HTMLParser``. Returns ``(errors, meta)``."""
    inspector = _HtmlSafetyInspector(svg_mode=False)
    inspector.feed(html_text)
    inspector.close()

    errors = list(inspector.errors)
    title = "".join(inspector.title_parts).strip()
    if not title:
        errors.append("Missing non-empty <title> element")
    if not inspector.has_main:
        errors.append("Missing HTML5 <main> landmark (or role='main')")

    return errors, {
        "title": title,
        "has_jsonld": inspector.has_jsonld,
        "canonical_epistemic_tag": inspector.canonical_tag or "LIVE_OBSERVED",
        "editorial_tag": inspector.editorial_tag or "[OBSERVED]",
    }


def validate_svg_safety(svg_text: str) -> list[str]:
    """Validate SVG visual assets via stdlib ``HTMLParser`` (zero scripts or event handlers)."""
    inspector = _HtmlSafetyInspector(svg_mode=True)
    inspector.feed(svg_text)
    inspector.close()
    errors = list(inspector.errors)
    if not inspector.has_svg_root:
        errors.append("Missing <svg> root element")
    return errors


def validate_raster_magic(raw_bytes: bytes, suffix: str) -> list[str]:
    """Verify magic bytes for PNG / JPEG / WebP raster assets."""
    if suffix == ".png" and not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return ["Invalid PNG magic header"]
    if suffix in (".jpg", ".jpeg") and not raw_bytes.startswith(b"\xff\xd8\xff"):
        return ["Invalid JPEG magic header"]
    if suffix == ".webp" and not (raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"):
        return ["Invalid WebP magic header"]
    return []


def validate_shard_json(data: Any) -> list[str]:
    """Validate a JSON shard payload against AFOS bitemporal & epistemic invariants."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["Shard root must be a JSON object"]

    for req in ("shard_id", "schema_version", "as_of_time", "known_at_time"):
        val = data.get(req)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Missing required string field '{req}'")

    for ts_key in ("as_of_time", "known_at_time"):
        val = data.get(ts_key)
        if isinstance(val, str) and val.strip() and not ISO_TS_RE.match(val.strip()):
            errors.append(f"Invalid ISO-8601 timestamp in '{ts_key}': {val!r}")

    data_keys = ("listed_2026", "issuers", "items", "records", "pipeline_2027", "stack_benchmarks")
    if not any(isinstance(data.get(k), list) and len(data[k]) > 0 for k in data_keys):
        errors.append(f"Shard must include at least one non-empty data list among {data_keys}")

    canon = data.get("canonical_epistemic_tag")
    if canon is not None and canon not in CANONICAL_EPISTEMIC_TAGS:
        errors.append(f"Invalid canonical_epistemic_tag={canon!r}; expected one of {CANONICAL_EPISTEMIC_TAGS}")

    ed = data.get("epistemic_tag")
    if ed is not None:
        normalized_ed = ed if str(ed).startswith("[") else f"[{ed}]"
        if normalized_ed not in ALLOWED_EDITORIAL_TAGS:
            errors.append(f"Unsupported editorial epistemic_tag={ed!r}")

    return errors


def _open_ooxml_safe(raw_bytes: bytes) -> zipfile.ZipFile:
    """Open an OOXML zip container safely with an uncompressed-size guard."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid OOXML archive: {exc}") from exc
    total = sum(info.file_size for info in zf.infolist())
    if total > MAX_ZIP_UNCOMPRESSED_BYTES:
        zf.close()
        raise ValueError(f"OOXML archive exceeds 50 MB uncompressed limit ({total} bytes)")
    return zf


def _render_markdown_basic(md_text: str) -> tuple[str, str]:
    """Minimal stdlib Markdown-to-HTML renderer; returns ``(inferred_title, body_html)``."""
    title = ""
    out: list[str] = []
    in_list = False
    in_code = False
    code_lines: list[str] = []
    table_rows: list[list[str]] = []

    def flush_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    def flush_table() -> None:
        nonlocal table_rows
        if not table_rows:
            return
        hdr = table_rows[0]
        body = [r for r in table_rows[1:] if not all(set(c.strip()) <= {"-", ":", " "} for c in r)]
        out.append('<div style="overflow-x:auto;"><table class="adam-table"><thead><tr>')
        out.append("".join(f"<th>{html.escape(c.strip())}</th>" for c in hdr))
        out.append("</tr></thead><tbody>")
        for row in body:
            out.append("<tr>" + "".join(f"<td>{html.escape(c.strip())}</td>" for c in row) + "</tr>")
        out.append("</tbody></table></div>")
        table_rows = []

    def inline_fmt(s: str) -> str:
        esc = html.escape(s)
        esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
        esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
        return esc

    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("```"):
            flush_list()
            flush_table()
            if in_code:
                out.append(f'<pre style="overflow:auto;padding:0.85rem;border-radius:6px;background:var(--adam-surface-2, #111622);">{html.escape(chr(10).join(code_lines))}</pre>')
                code_lines = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(line)
            continue
        if s.startswith("|") and s.endswith("|") and len(s) > 2:
            flush_list()
            table_rows.append([c for c in s.strip("|").split("|")])
            continue
        flush_table()
        if not s:
            flush_list()
            continue
        if s.startswith("# "):
            flush_list()
            if not title:
                title = s[2:].strip()
            out.append(f"<h1>{inline_fmt(s[2:].strip())}</h1>")
        elif s.startswith("## "):
            flush_list()
            out.append(f"<h2>{inline_fmt(s[3:].strip())}</h2>")
        elif s.startswith("### "):
            flush_list()
            out.append(f"<h3>{inline_fmt(s[4:].strip())}</h3>")
        elif s.startswith(("- ", "* ")):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline_fmt(s[2:].strip())}</li>")
        elif s.startswith("> "):
            flush_list()
            out.append(f'<blockquote style="border-left:3px solid var(--adam-accent-gold);padding-left:0.85rem;margin:0.75rem 0;color:var(--adam-text-muted);">{inline_fmt(s[2:].strip())}</blockquote>')
        else:
            flush_list()
            out.append(f"<p>{inline_fmt(s)}</p>")

    flush_list()
    flush_table()
    if in_code and code_lines:
        out.append(f"<pre>{html.escape(chr(10).join(code_lines))}</pre>")
    return title, "\n".join(out)


def _extract_docx_html(raw_bytes: bytes) -> tuple[str, str]:
    """Extract headings, paragraphs, and tables from a ``.docx`` file using Python stdlib."""
    with _open_ooxml_safe(raw_bytes) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Invalid .docx: missing word/document.xml")
        root = ET.fromstring(zf.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    body = root.find("w:body", ns)
    if body is None:
        raise ValueError("Invalid .docx: missing w:body")

    title = ""
    parts: list[str] = []
    for child in body:
        tag = child.tag.split("}")[-1]
        if tag == "p":
            texts = [t.text or "" for t in child.findall(".//w:t", ns)]
            para = "".join(texts).strip()
            if not para:
                continue
            pstyle = child.find("./w:pPr/w:pStyle", ns)
            style_val = (pstyle.attrib.get(f"{{{ns['w']}}}val", "") if pstyle is not None else "").lower()
            if "heading1" in style_val or "title" in style_val:
                if not title:
                    title = para
                parts.append(f"<h2>{html.escape(para)}</h2>")
            elif "heading" in style_val:
                parts.append(f"<h3>{html.escape(para)}</h3>")
            else:
                parts.append(f"<p>{html.escape(para)}</p>")
        elif tag == "tbl":
            rows_html: list[str] = []
            for r_idx, tr in enumerate(child.findall("./w:tr", ns)):
                cell_tag = "th" if r_idx == 0 else "td"
                cells = []
                for tc in tr.findall("./w:tc", ns):
                    ctext = " ".join("".join(t.text or "" for t in p.findall(".//w:t", ns)).strip() for p in tc.findall(".//w:p", ns)).strip()
                    cells.append(f"<{cell_tag}>{html.escape(ctext)}</{cell_tag}>")
                rows_html.append("<tr>" + "".join(cells) + "</tr>")
            if rows_html:
                parts.append('<div style="overflow-x:auto;"><table class="adam-table">' + "".join(rows_html) + "</table></div>")
    return title, "\n".join(parts) or "<p><em>Document contains no extractable text paragraphs.</em></p>"


def _extract_csv_html(csv_text: str, max_rows: int = 200) -> str:
    rows = list(csv.reader(io.StringIO(csv_text)))
    if not rows:
        return "<p><em>Empty CSV file.</em></p>"
    hdr = rows[0]
    body = rows[1 : max_rows + 1]
    out = ['<div style="overflow-x:auto;"><table class="adam-table"><thead><tr>']
    out.append("".join(f"<th>{html.escape(c)}</th>" for c in hdr))
    out.append("</tr></thead><tbody>")
    for r in body:
        out.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>")
    out.append("</tbody></table></div>")
    if len(rows) - 1 > max_rows:
        out.append(f'<p class="adam-mono" style="font-size:0.75rem;color:var(--adam-text-muted);">Showing first {max_rows} of {len(rows) - 1} rows. Download the full CSV above.</p>')
    return "\n".join(out)


def _extract_xlsx_html(raw_bytes: bytes, max_rows: int = 120) -> str:
    """Extract first worksheet cells from an ``.xlsx`` workbook using Python stdlib."""
    with _open_ooxml_safe(raw_bytes) as zf:
        names = set(zf.namelist())
        sheets = sorted(n for n in names if re.match(r"^xl/worksheets/sheet\d+\.xml$", n))
        if not sheets:
            raise ValueError("Invalid .xlsx: no worksheet XML found")
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root:
                shared.append("".join(el.text or "" for el in si.iter() if el.tag.endswith("}t") or el.tag == "t"))
        ws_root = ET.fromstring(zf.read(sheets[0]))

    rows: list[list[str]] = []
    for row_el in ws_root.iter():
        if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
            continue
        vals: list[str] = []
        for c_el in row_el:
            if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                continue
            ctype = c_el.attrib.get("t", "")
            v_el = next((ch for ch in c_el if ch.tag.endswith("}v") or ch.tag == "v"), None)
            is_el = next((ch for ch in c_el if ch.tag.endswith("}is") or ch.tag == "is"), None)
            if ctype == "s" and v_el is not None and v_el.text is not None:
                idx = int(v_el.text)
                vals.append(shared[idx] if 0 <= idx < len(shared) else v_el.text)
            elif ctype == "inlineStr" and is_el is not None:
                vals.append("".join(el.text or "" for el in is_el.iter() if el.tag.endswith("}t") or el.tag == "t"))
            elif v_el is not None and v_el.text is not None:
                vals.append(v_el.text)
            else:
                vals.append("")
        if any(v.strip() for v in vals):
            rows.append(vals)
        if len(rows) > max_rows:
            break

    if not rows:
        return "<p><em>Workbook first sheet contains no populated rows.</em></p>"
    out = ['<div style="overflow-x:auto;"><table class="adam-table"><thead><tr>']
    out.append("".join(f"<th>{html.escape(c)}</th>" for c in rows[0]))
    out.append("</tr></thead><tbody>")
    for r in rows[1:]:
        out.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def _extract_pptx_html(raw_bytes: bytes) -> tuple[str, str]:
    """Extract slide text frames from a ``.pptx`` deck using Python stdlib."""
    with _open_ooxml_safe(raw_bytes) as zf:
        slide_names = sorted(
            (n for n in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", n)),
            key=lambda s: int(re.search(r"slide(\d+)\.xml$", s).group(1)),
        )
        if not slide_names:
            raise ValueError("Invalid .pptx: no slide XML files found")
        title = ""
        cards: list[str] = []
        for idx, sname in enumerate(slide_names, 1):
            sroot = ET.fromstring(zf.read(sname))
            lines = [el.text.strip() for el in sroot.iter() if (el.tag.endswith("}t") or el.tag == "t") and el.text and el.text.strip()]
            heading = lines[0] if lines else f"Slide {idx}"
            if idx == 1 and lines:
                title = heading
            bullets = "".join(f"<li>{html.escape(ln)}</li>" for ln in lines[1:])
            cards.append(
                f'<section class="adam-panel" style="margin-bottom:0.85rem;padding:1rem;">'
                f'<div class="adam-mono" style="font-size:0.72rem;color:var(--adam-accent-gold);">SLIDE {idx:02d} / {len(slide_names):02d}</div>'
                f'<h2 style="margin:0.3rem 0 0.5rem;font-size:1.15rem;">{html.escape(heading)}</h2>'
                f'{"<ul>" + bullets + "</ul>" if bullets else ""}'
                f"</section>"
            )
    return title, "\n".join(cards)


def build_wrapped_publication_html(
    *,
    title: str,
    slug: str,
    cadence: str,
    source_filename: str,
    file_rel_url: str,
    format_label: str,
    body_html: str,
    prov_doc: dict[str, Any],
    size_bytes: int,
) -> str:
    """Wrap any drop-in document/spreadsheet/deck/PDF in a 6-skin ADAM OS HTML publication page."""
    prov_json = json.dumps(prov_doc, indent=2, sort_keys=True).replace("</", "<\\/")
    posix_sha = html.escape(str(prov_doc["digests"]["artifact_posix_sha256"]))
    as_of = html.escape(str(prov_doc["as_of_time"]))
    known_at = html.escape(str(prov_doc["known_at_time"]))
    size_kb = max(1, size_bytes // 1024)
    return (
        '<!DOCTYPE html>\n'
        '<html lang="en" data-theme="obsidian" data-afos-tag="LIVE_OBSERVED" data-editorial-tag="[OBSERVED]">\n'
        '<head>\n'
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        f'  <title>{html.escape(title)} // ADAM OS ({html.escape(format_label)})</title>\n'
        f'  <meta property="og:title" content="{html.escape(title)} // ADAM OS" />\n'
        '  <meta property="og:image" content="https://adamvangrover.github.io/adam/assets/media/editorial/og-adam-os.png" />\n'
        '  <meta name="twitter:card" content="summary_large_image" />\n'
        '  <link rel="icon" type="image/svg+xml" href="../assets/media/svg/favicon.svg" />\n'
        '  <link rel="stylesheet" href="../shared/ui/adam_tokens.css" />\n'
        '  <link rel="stylesheet" href="../shared/ui/adam_print.css" media="print" />\n'
        '  <script src="../shared/ui/adam_shell.js" defer></script>\n'
        f'  <script type="application/ld+json">\n{prov_json}\n  </script>\n'
        '</head>\n'
        '<body>\n'
        '  <a class="adam-skip-link" href="#main-content">Skip to publication</a>\n'
        '  <div id="adam-shell-mount"></div>\n'
        '  <main id="main-content" class="adam-container" style="padding-top:1.25rem;padding-bottom:2.5rem;">\n'
        '    <p class="adam-mono" style="margin:0 0 0.5rem;font-size:0.75rem;color:var(--adam-accent-gold);">'
        '<a href="../publications.html">← Publications Newsroom</a> &nbsp;·&nbsp; '
        '<a href="../index.html">Launchpad</a> &nbsp;·&nbsp; '
        '<a href="../media/index.html">Media Vault</a> &nbsp;·&nbsp; '
        f'CADENCE: {html.escape(cadence.upper())}</p>\n'
        '    <section class="adam-panel" style="padding:1.25rem 1.4rem;margin-bottom:1rem;">\n'
        '      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.75rem;">\n'
        '        <div>\n'
        f'          <h1 style="margin:0 0 0.35rem;font-size:1.55rem;">{html.escape(title)}</h1>\n'
        f'          <div class="adam-mono" style="font-size:0.73rem;color:var(--adam-text-muted);">FORMAT: {html.escape(format_label)} ({size_kb} KB) · AS-OF: {as_of} · KNOWN-AT: {known_at} · SHA-256: {posix_sha[:16]}…</div>\n'
        '        </div>\n'
        '        <div style="display:flex;gap:0.5rem;flex-wrap:wrap;">\n'
        f'          <a class="adam-btn adam-btn-primary" href="{html.escape(file_rel_url)}" download="{html.escape(source_filename)}">Download {html.escape(format_label)} ↓</a>\n'
        '          <a class="adam-btn" href="../site_map.json">site_map.json</a>\n'
        '        </div>\n'
        '      </div>\n'
        '    </section>\n'
        '    <article class="adam-panel" style="padding:1.25rem 1.4rem;" data-afos-tag="LIVE_OBSERVED" data-editorial-tag="[OBSERVED]">\n'
        f'{body_html}\n'
        '    </article>\n'
        '  </main>\n'
        '</body>\n'
        '</html>\n'
    )


def build_prov_sidecar(
    *,
    artifact_rel_path: str,
    cadence: str,
    as_of_time: str,
    known_at_time: str,
    posix_sha256: str,
    afos_parity_sha256: str,
    canonical_epistemic_tag: str = "LIVE_OBSERVED",
    editorial_tag: str = "[OBSERVED]",
    jsonlogic_version: str = "pdil_v30.next.2026-11-25",
    source_filename: str = "",
) -> dict[str, Any]:
    """Build W3C PROV-O JSON-LD sidecar with bitemporal timestamps and dual SHA-256 parity."""
    return {
        "@context": {
            "@vocab": "https://schema.org/",
            "prov": "http://www.w3.org/ns/prov#",
        },
        "@type": ["Dataset", "prov:Entity"],
        "record_type": "afos_dropin_assurance_seal",
        "schema_version": "afos-bitemporal-v1.0",
        "jsonLogic_version": jsonlogic_version,
        "cadence": cadence,
        "target_path": artifact_rel_path,
        "source_filename": source_filename,
        "as_of_time": as_of_time,
        "known_at_time": known_at_time,
        "canonical_epistemic_tag": canonical_epistemic_tag,
        "editorial_tag": editorial_tag,
        "materiality_tier": 2,
        "digests": {
            "artifact_posix_sha256": posix_sha256,
            "artifact_afos_parity_sha256": afos_parity_sha256,
        },
    }


def _stamp_html_prov_jsonld(html_text: str, prov_doc: dict[str, Any]) -> str:
    """Inject a W3C PROV-O JSON-LD block into ``<head>`` if none is present."""
    block = (
        '  <script type="application/ld+json">\n'
        + json.dumps(prov_doc, indent=2, sort_keys=True).replace("</", "<\\/")
        + "\n  </script>\n"
    )
    lower = html_text.lower()
    idx = lower.find("</head>")
    if idx != -1:
        return html_text[:idx] + block + html_text[idx:]
    return block + html_text


def _update_shard_manifest(shards_dir: Path, filename: str, posix_sha: str) -> Path:
    manifest_path = shards_dir / "manifest.sha256"
    entries: dict[str, str] = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                entries[parts[1].strip()] = parts[0].strip()
    entries[filename] = posix_sha
    ordered = [f"{entries[k]}  {k}" for k in sorted(entries)]
    manifest_path.write_text("\n".join(ordered) + "\n", encoding="utf-8")
    return manifest_path


def _register_cadence_entry(repo: Path, cadence: str, entry: dict[str, Any]) -> Path:
    reg_path = repo / "data" / "publications" / "cadence_registry.json"
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    if reg_path.is_file():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
    else:
        reg = {
            "schema_version": "afos-cadence-registry-v1.0",
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cadences": {"daily": [], "weekly": [], "quarterly": []},
        }
    cadences = reg.setdefault("cadences", {"daily": [], "weekly": [], "quarterly": []})
    for slot in VALID_CADENCES:
        cadences.setdefault(slot, [])
        cadences[slot] = [x for x in cadences[slot] if x.get("slug") != entry["slug"]]
    cadences[cadence].insert(0, entry)
    reg["updated_at"] = entry.get("known_at_time") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    reg_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    return reg_path


def _register_media_manifest(repo: Path, item: dict[str, Any]) -> Path:
    manifest_path = repo / "assets" / "media" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"schema_version": "afos-media-manifest-v1.0", "updated_at": "", "count": 0, "items": []}
    items = [x for x in (manifest.get("items") or []) if x.get("path") != item["path"]]
    items.insert(0, item)
    manifest["items"] = items
    manifest["count"] = len(items)
    manifest["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def discover_dropin_files(repo: Path) -> list[Path]:
    """Scan repo root and optional ``dropin/`` directory for candidate drop-in artifacts."""
    found: list[Path] = []
    for p in sorted(repo.iterdir()):
        if p.is_file() and p.suffix.lower() in ALL_SUPPORTED_EXTS and p.name not in PROTECTED_ROOT_FILES:
            found.append(p)
    dropin_dir = repo / "dropin"
    if dropin_dir.is_dir():
        for p in sorted(dropin_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in ALL_SUPPORTED_EXTS:
                found.append(p)
    return found


def ingest_file(
    repo: Path,
    src_path: Path,
    *,
    cadence: str,
    as_of_time: str | None = None,
    keep_source: bool = False,
) -> dict[str, Any]:
    """Validate, seal, archive, and register a single drop-in artifact."""
    if cadence not in VALID_CADENCES:
        raise ValueError(f"Unsupported cadence {cadence!r}; expected one of {VALID_CADENCES}")

    confined = resolve_confined_path(repo, src_path)
    if not confined.is_file():
        raise FileNotFoundError(f"Drop-in file not found: {src_path}")

    suffix = confined.suffix.lower()
    if suffix not in ALL_SUPPORTED_EXTS:
        raise ValueError(f"Unsupported drop-in file type '{suffix}'; supported: {sorted(ALL_SUPPORTED_EXTS)}")

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw_bytes = confined.read_bytes()

    # 1. JSON shard path
    if suffix == ".json":
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON syntax in {confined.name}: {exc}") from exc

        errors = validate_shard_json(payload)
        if errors:
            raise ValueError("JSON shard validation failed: " + "; ".join(errors))

        shards_dir = repo / "workstation" / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        canonical_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        posix_sha, afos_sha = compute_parity_digests(canonical_bytes)

        dest = shards_dir / confined.name
        dest.write_bytes(canonical_bytes)
        _update_shard_manifest(shards_dir, dest.name, posix_sha)

        prov = build_prov_sidecar(
            artifact_rel_path=f"workstation/shards/{dest.name}",
            cadence=cadence,
            as_of_time=as_of_time or str(payload["as_of_time"]),
            known_at_time=now_iso,
            posix_sha256=posix_sha,
            afos_parity_sha256=afos_sha,
            canonical_epistemic_tag=str(payload.get("canonical_epistemic_tag", "LIVE_OBSERVED")),
            editorial_tag=str(payload.get("epistemic_tag", "[OBSERVED]")),
            jsonlogic_version=str(payload.get("jsonLogic_version", "pdil_v30.next.2026-11-25")),
            source_filename=confined.name,
        )
        prov_dest = shards_dir / f"{dest.stem}.prov.jsonld"
        prov_dest.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        slug = slugify(dest.stem)
        entry = {
            "slug": slug,
            "title": str(payload.get("title") or payload.get("shard_id") or dest.stem),
            "kind": "json_shard",
            "shard_path": f"workstation/shards/{dest.name}",
            "path": f"workstation/shards/{dest.name}",
            "url": f"/adam/workstation/shards/{dest.name}",
            "as_of_time": prov["as_of_time"],
            "known_at_time": now_iso,
            "epistemic_tag": prov["canonical_epistemic_tag"],
            "editorial_tag": prov["editorial_tag"],
            "artifact_posix_sha256": posix_sha,
            "artifact_afos_parity_sha256": afos_sha,
        }
        _register_cadence_entry(repo, cadence, entry)
        if not keep_source and confined.resolve() != dest.resolve():
            confined.unlink()
        return {
            "status": "PASS",
            "kind": "json_shard",
            "cadence": cadence,
            "slug": slug,
            "destination": str(dest.relative_to(repo.resolve())),
            "prov_sidecar": str(prov_dest.relative_to(repo.resolve())),
            "artifact_posix_sha256": posix_sha,
            "artifact_afos_parity_sha256": afos_sha,
            "as_of_time": prov["as_of_time"],
            "known_at_time": now_iso,
        }

    # 2. Image / SVG visual asset path -> assets/media/
    if suffix in SUPPORTED_IMAGE_EXTS:
        if suffix == ".svg":
            svg_text = raw_bytes.decode("utf-8")
            svg_errs = validate_svg_safety(svg_text)
            if svg_errs:
                raise ValueError("SVG safety validation failed: " + "; ".join(svg_errs))
            sub_dir = repo / "assets" / "media" / "svg"
            kind = "architecture_svg"
        else:
            img_errs = validate_raster_magic(raw_bytes, suffix)
            if img_errs:
                raise ValueError("Image validation failed: " + "; ".join(img_errs))
            sub_dir = repo / "assets" / "media" / "editorial"
            kind = "editorial_cover"
        sub_dir.mkdir(parents=True, exist_ok=True)
        slug = slugify(confined.stem)
        dest = sub_dir / f"{slug}{suffix}"
        dest.write_bytes(raw_bytes)
        posix_sha, afos_sha = compute_parity_digests(raw_bytes)
        rel_path = dest.relative_to(repo.resolve()).as_posix()
        media_item = {
            "slug": slug,
            "title": slug.replace("-", " ").title(),
            "kind": kind,
            "format": suffix.lstrip("."),
            "path": rel_path,
            "url": f"/adam/{rel_path}",
            "bytes": len(raw_bytes),
            "width": None,
            "height": None,
            "sha256": posix_sha,
            "recommended_use": f"Drop-in {cadence} editorial visual",
            "canonical_epistemic_tag": "LIVE_OBSERVED",
            "editorial_tag": "[EDITORIAL]",
        }
        _register_media_manifest(repo, media_item)
        if not keep_source and confined.resolve() != dest.resolve():
            confined.unlink()
        return {
            "status": "PASS",
            "kind": "media_asset",
            "cadence": cadence,
            "slug": slug,
            "destination": rel_path,
            "published_url": f"/adam/{rel_path}",
            "markdown_embed": f"![{media_item['title']}]({rel_path})",
            "html_embed": f'<figure data-editorial-tag="[EDITORIAL]"><img src="/adam/{rel_path}" alt="{media_item["title"]}" loading="lazy" /></figure>',
            "artifact_posix_sha256": posix_sha,
            "artifact_afos_parity_sha256": afos_sha,
            "as_of_time": as_of_time or now_iso,
            "known_at_time": now_iso,
        }

    # 3. Standalone HTML terminal path
    if suffix == ".html":
        raw_text = raw_bytes.decode("utf-8")
        errors, meta = validate_html_safety(raw_text)
        if errors:
            raise ValueError("HTML safety validation failed: " + "; ".join(errors))

        slug = slugify(confined.stem)
        pubs_html_dir = repo / "data" / "publications" / "html"
        pubs_html_dir.mkdir(parents=True, exist_ok=True)
        dest = pubs_html_dir / f"{slug}.html"

        effective_as_of = as_of_time or now_iso
        posix_pre, afos_pre = compute_parity_digests(raw_bytes)
        prov = build_prov_sidecar(
            artifact_rel_path=f"publications/{slug}.html",
            cadence=cadence,
            as_of_time=effective_as_of,
            known_at_time=now_iso,
            posix_sha256=posix_pre,
            afos_parity_sha256=afos_pre,
            canonical_epistemic_tag=meta["canonical_epistemic_tag"],
            editorial_tag=meta["editorial_tag"],
            source_filename=confined.name,
        )

        final_html = raw_text if meta["has_jsonld"] else _stamp_html_prov_jsonld(raw_text, prov)
        final_bytes = final_html.encode("utf-8")
        posix_sha, afos_sha = compute_parity_digests(final_bytes)
        prov["digests"]["artifact_posix_sha256"] = posix_sha
        prov["digests"]["artifact_afos_parity_sha256"] = afos_sha

        dest.write_bytes(final_bytes)
        prov_dest = pubs_html_dir / f"{slug}.prov.jsonld"
        prov_dest.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        entry = {
            "slug": slug,
            "title": meta["title"],
            "kind": "html_terminal",
            "source_path": f"data/publications/html/{slug}.html",
            "path": f"publications/{slug}.html",
            "url": f"/adam/publications/{slug}.html",
            "as_of_time": effective_as_of,
            "known_at_time": now_iso,
            "epistemic_tag": meta["canonical_epistemic_tag"],
            "editorial_tag": meta["editorial_tag"],
            "artifact_posix_sha256": posix_sha,
            "artifact_afos_parity_sha256": afos_sha,
        }
        _register_cadence_entry(repo, cadence, entry)
        if not keep_source and confined.resolve() != dest.resolve():
            confined.unlink()
        return {
            "status": "PASS",
            "kind": "html_terminal",
            "cadence": cadence,
            "slug": slug,
            "destination": str(dest.relative_to(repo.resolve())),
            "published_url": f"/adam/publications/{slug}.html",
            "prov_sidecar": str(prov_dest.relative_to(repo.resolve())),
            "artifact_posix_sha256": posix_sha,
            "artifact_afos_parity_sha256": afos_sha,
            "as_of_time": effective_as_of,
            "known_at_time": now_iso,
        }

    # 4. Multi-format documents, spreadsheets, decks & PDFs -> auto-wrapped 6-skin HTML + raw download
    slug = slugify(confined.stem)
    default_title = slug.replace("-", " ").title()
    file_dir = repo / "data" / "publications" / "files" / slug
    file_dir.mkdir(parents=True, exist_ok=True)
    safe_fname = f"{slug}{suffix}"
    raw_dest = file_dir / safe_fname
    rel_download = f"files/{slug}/{safe_fname}"

    if suffix == ".pdf":
        if not raw_bytes.startswith(b"%PDF-"):
            raise ValueError(f"Invalid PDF file {confined.name}: missing %PDF- header")
        title = default_title
        body_html = (
            f'<p>Institutional PDF deliverable sealed and archived at <code>publications/{rel_download}</code>.</p>'
            f'<p><a class="adam-btn adam-btn-primary" href="{html.escape(rel_download)}" target="_blank" rel="noopener">Open PDF in Browser ↗</a></p>'
        )
        fmt_label = "PDF"
    elif suffix == ".md":
        md_text = raw_bytes.decode("utf-8")
        inferred, body_html = _render_markdown_basic(md_text)
        title = inferred or default_title
        fmt_label = "Markdown"
    elif suffix == ".txt":
        txt_text = raw_bytes.decode("utf-8")
        first_line = next((ln.strip() for ln in txt_text.splitlines() if ln.strip()), "")
        title = first_line[:90] if first_line else default_title
        body_html = f'<pre style="white-space:pre-wrap;font-family:var(--adam-font-mono);font-size:0.86rem;line-height:1.55;">{html.escape(txt_text)}</pre>'
        fmt_label = "Text Note"
    elif suffix == ".docx":
        inferred, body_html = _extract_docx_html(raw_bytes)
        title = inferred or default_title
        fmt_label = "DOCX"
    elif suffix == ".csv":
        title = default_title
        body_html = _extract_csv_html(raw_bytes.decode("utf-8"))
        fmt_label = "CSV"
    elif suffix == ".xlsx":
        title = default_title
        body_html = _extract_xlsx_html(raw_bytes)
        fmt_label = "XLSX"
    elif suffix == ".pptx":
        inferred, body_html = _extract_pptx_html(raw_bytes)
        title = inferred or default_title
        fmt_label = "PPTX"
    else:
        raise ValueError(f"Unhandled format: {suffix}")

    raw_dest.write_bytes(raw_bytes)
    posix_sha, afos_sha = compute_parity_digests(raw_bytes)
    effective_as_of = as_of_time or now_iso
    prov = build_prov_sidecar(
        artifact_rel_path=f"publications/{rel_download}",
        cadence=cadence,
        as_of_time=effective_as_of,
        known_at_time=now_iso,
        posix_sha256=posix_sha,
        afos_parity_sha256=afos_sha,
        canonical_epistemic_tag="LIVE_OBSERVED",
        editorial_tag="[OBSERVED]",
        source_filename=confined.name,
    )

    wrapper_html = build_wrapped_publication_html(
        title=title,
        slug=slug,
        cadence=cadence,
        source_filename=safe_fname,
        file_rel_url=rel_download,
        format_label=fmt_label,
        body_html=body_html,
        prov_doc=prov,
        size_bytes=len(raw_bytes),
    )
    pubs_html_dir = repo / "data" / "publications" / "html"
    pubs_html_dir.mkdir(parents=True, exist_ok=True)
    html_dest = pubs_html_dir / f"{slug}.html"
    html_dest.write_text(wrapper_html, encoding="utf-8")

    prov_dest = pubs_html_dir / f"{slug}.prov.jsonld"
    prov_dest.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    entry = {
        "slug": slug,
        "title": title,
        "kind": f"wrapped_{suffix.lstrip('.')}",
        "source_path": f"data/publications/files/{slug}/{safe_fname}",
        "path": f"publications/{slug}.html",
        "url": f"/adam/publications/{slug}.html",
        "download_url": f"/adam/publications/{rel_download}",
        "as_of_time": effective_as_of,
        "known_at_time": now_iso,
        "epistemic_tag": "LIVE_OBSERVED",
        "editorial_tag": "[OBSERVED]",
        "artifact_posix_sha256": posix_sha,
        "artifact_afos_parity_sha256": afos_sha,
    }
    _register_cadence_entry(repo, cadence, entry)
    if not keep_source and confined.resolve() != raw_dest.resolve():
        confined.unlink()
    return {
        "status": "PASS",
        "kind": f"wrapped_{suffix.lstrip('.')}",
        "cadence": cadence,
        "slug": slug,
        "destination": str(html_dest.relative_to(repo.resolve())),
        "raw_file": str(raw_dest.relative_to(repo.resolve())),
        "published_url": f"/adam/publications/{slug}.html",
        "download_url": f"/adam/publications/{rel_download}",
        "prov_sidecar": str(prov_dest.relative_to(repo.resolve())),
        "artifact_posix_sha256": posix_sha,
        "artifact_afos_parity_sha256": afos_sha,
        "as_of_time": effective_as_of,
        "known_at_time": now_iso,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate, seal, archive, and cadence-register multi-format drop-in deliverables."
    )
    parser.add_argument(
        "--cadence",
        required=True,
        choices=VALID_CADENCES,
        help="Target publication cadence slot in _site/site_map.json.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (defaults to current ADAM repo).",
    )
    parser.add_argument(
        "--as-of-time",
        default=None,
        help="Optional ISO-8601 as_of_time override for PROV-O stamping.",
    )
    parser.add_argument(
        "--keep-source",
        action="store_true",
        help="Keep the original drop-in file in place instead of moving it.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip invoking scripts/build_pages_site.py after archiving.",
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Specific drop-in file path(s) inside repo root or dropin/. If omitted, scans both.",
    )
    args = parser.parse_args(argv)

    repo = args.repo_root.resolve()
    halt_path = _check_kill_latch(repo)
    if halt_path is not None:
        receipt = {
            "layer0_verdict": "HOLD",
            "exit_code": HOLD,
            "reason": f"Kill latch active: {halt_path}",
            "ingested": [],
        }
        print(json.dumps(receipt, indent=2))
        return HOLD

    targets = [Path(f) for f in args.files] if args.files else discover_dropin_files(repo)
    if not targets:
        receipt = {
            "layer0_verdict": "HOLD",
            "exit_code": HOLD,
            "reason": "No supported drop-in files found in repo root or dropin/.",
            "ingested": [],
        }
        print(json.dumps(receipt, indent=2))
        return HOLD

    ingested: list[dict[str, Any]] = []
    try:
        for t in targets:
            res = ingest_file(
                repo,
                t,
                cadence=args.cadence,
                as_of_time=args.as_of_time,
                keep_source=args.keep_source,
            )
            ingested.append(res)
    except (ValueError, FileNotFoundError, OSError) as exc:
        receipt = {
            "layer0_verdict": "FAIL",
            "exit_code": FAIL,
            "reason": str(exc),
            "ingested": ingested,
        }
        print(json.dumps(receipt, indent=2))
        return FAIL

    pages_build_rc: int | None = None
    if not args.skip_build:
        builder = repo / "scripts" / "build_pages_site.py"
        if builder.is_file():
            proc = subprocess.run(
                [sys.executable, str(builder), "--out", str(repo / "_site"), "--skip-npm", "--deterministic"],
                cwd=repo,
                capture_output=True,
                text=True,
            )
            pages_build_rc = proc.returncode
            if proc.returncode != 0:
                receipt = {
                    "layer0_verdict": "FAIL" if proc.returncode == FAIL else "HOLD",
                    "exit_code": proc.returncode if proc.returncode in (HOLD, FAIL) else FAIL,
                    "reason": f"scripts/build_pages_site.py failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}",
                    "ingested": ingested,
                }
                print(json.dumps(receipt, indent=2))
                return receipt["exit_code"]

    receipt = {
        "layer0_verdict": "PASS",
        "exit_code": PASS,
        "cadence": args.cadence,
        "pages_build_rc": pages_build_rc,
        "ingested": ingested,
    }
    print(json.dumps(receipt, indent=2))
    return PASS


if __name__ == "__main__":
    sys.exit(main())
