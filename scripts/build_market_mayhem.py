#!/usr/bin/env python3
"""Deterministic HTML/PDF build of a Market Mayhem acceptance kit (Python 3.12 stdlib only, no Node/pnpm).

Reads the kit's CSV, ``*.prov.json`` and ``pdil_v30_next.json`` plus ``scripts/templates/market_mayhem_kit.{html,css}``
(and any ``*.css`` patch in the kit, appended in name order) and writes ``<kit>/rendered/<stem>.html``, ``<stem>.pdf`` and
``BUILD_SHA256SUMS``. Output bytes depend only on the inputs: no timestamps, sorted iteration, LF newlines.

    python scripts/build_market_mayhem.py            # rebuild the committed artifacts
    python scripts/build_market_mayhem.py --check    # rebuild in memory, diff against the committed bytes

Exit codes: 0 PASS, 2 HOLD (kill latch set or toolchain not the pinned one), 4 FAIL (missing input or stale artifact).
The page only displays kit data; PDIL rules are evaluated by ``adam slice``, never here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import os
import sys
from pathlib import Path
from string import Template

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KIT = REPO_ROOT / "reports" / "market_mayhem" / "2026-11-25"
TEMPLATES = REPO_ROOT / "scripts" / "templates"
PINNED_PYTHON = (3, 12)
GENERATOR = "adam scripts/build_market_mayhem.py v1 (python 3.12 stdlib)"
HOLD, FAIL = 2, 4
GATE_FIELDS = ("layer0_status", "is_tier2_publication", "requires_human_approval", "layer1_composite_score",
               "effective_autonomous_score")


class BuildError(RuntimeError):
    pass


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def _label(path: Path, kit: Path) -> str:
    """Location-independent input label, so a scratch copy of the kit rebuilds the same bytes."""
    return f"kit/{path.name}" if path.parent == kit else _rel(path)


def load_kit(kit: Path) -> dict:
    provs, csvs = sorted(kit.glob("*.prov.json")), sorted(kit.glob("*.csv"))
    pdil_path = kit / "pdil_v30_next.json"
    if len(provs) != 1 or len(csvs) != 1 or not pdil_path.is_file():
        raise BuildError(f"{kit}: need exactly one *.prov.json, one *.csv and pdil_v30_next.json")
    css_paths = [TEMPLATES / "market_mayhem_kit.css", *sorted(kit.glob("*.css"))]
    inputs = [TEMPLATES / "market_mayhem_kit.html", *css_paths, csvs[0], provs[0], pdil_path]
    raw = {p: p.read_bytes() for p in inputs}
    for p in css_paths:
        if b"</style" in raw[p].lower():
            raise BuildError(f"{_rel(p)}: stylesheet must not contain '</style'")
    pdil = json.loads(raw[pdil_path])
    version = pdil.get("jsonLogic_version")
    if not isinstance(version, str) or not version.strip():
        raise BuildError(f"{_rel(pdil_path)}: missing jsonLogic_version (Layer 0 FAIL)")
    return {
        "stem": csvs[0].stem,
        "prov": json.loads(raw[provs[0]]),
        "pdil": pdil,
        "rows": list(csv.DictReader(io.StringIO(raw[csvs[0]].decode("utf-8-sig")))),
        "template": raw[inputs[0]].decode("utf-8"),
        "css": "\n".join(raw[p].decode("utf-8").rstrip("\n") for p in css_paths),
        "inputs": [(_label(p, kit), _sha(raw[p])) for p in inputs],
    }


def _facts(kit: dict) -> dict:
    prov, pdil = kit["prov"], kit["pdil"]
    gate = prov.get("governance_gate") or {}
    sealed = {e.get("envelope_id"): bool(e.get("artifact_sha256")) for e in prov.get("evidence_envelopes") or []}
    status = str(gate.get("layer0_status") or "HOLD")
    build_id = _sha("\n".join(f"{d}  {p}" for p, d in kit["inputs"]).encode())[:16]
    return {
        "title": f"Market Mayhem {prov.get('issue_id', '').removeprefix('MARKET-MAYHEM-')}".strip(),
        "issue_id": str(prov.get("issue_id")), "jsonlogic_version": str(pdil.get("jsonLogic_version")),
        "build_id": build_id, "layer0_status": status,
        "note": ("Not for publication: the kit is unsealed or awaiting Tier 2 human approval."
                 if status != "PASS" else "Layer 0 PASS recorded in the kit header."),
        "gate": [(k, gate.get(k)) for k in GATE_FIELDS],
        "series": [{**r, "sealed": "yes" if sealed.get(r.get("envelope_id")) else "no"} for r in kit["rows"]],
        "summary": sorted((prov.get("epistemic_summary") or {}).items()),
        "rules": sorted((pdil.get("rules") or {})),
        "inputs": kit["inputs"],
    }


def _row(*cells: object, pending: bool = False) -> str:
    cls = ' class="mm-pending"' if pending else ""
    return f"<tr{cls}>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in cells) + "</tr>"


def render_html(kit: dict) -> bytes:
    f = _facts(kit)
    esc = html.escape
    page = Template(kit["template"]).substitute(
        generator=esc(GENERATOR), build_id=f["build_id"], jsonlogic_version=esc(f["jsonlogic_version"]),
        title=esc(f["title"]), issue_id=esc(f["issue_id"]), layer0_status=esc(f["layer0_status"]),
        gate_class=esc(f["layer0_status"].lower()), gate_note=esc(f["note"]), css=kit["css"],
        gate_rows="\n".join(f"<dt>{esc(k)}</dt><dd><code>{esc(json.dumps(v))}</code></dd>" for k, v in f["gate"]),
        series_rows="\n".join(
            _row(r.get("series"), r.get("unit"), r.get("value"), r.get("epistemic_class"), r.get("envelope_id"),
                 r["sealed"], r.get("canonical_uri") or "-", pending=r.get("value") == "PENDING")
            for r in f["series"]),
        summary_rows="\n".join(_row(k, v) for k, v in f["summary"]),
        rule_items="\n".join(f"<li><code>{esc(name)}</code></li>" for name in f["rules"]),
        input_rows="\n".join(f"<tr><td><code>{esc(p)}</code></td><td><code>{d}</code></td></tr>"
                             for p, d in f["inputs"]),
    )
    return page.replace("\r\n", "\n").encode("utf-8")


def _pdf_text(value: object) -> str:
    text = str(value).encode("ascii", "replace").decode("ascii")
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pdf_lines(f: dict) -> list[tuple[int, str]]:
    lines = [(16, f["title"]), (9, f"Issue {f['issue_id']} | PDIL {f['jsonlogic_version']} | build {f['build_id']}"),
             (9, ""), (12, f"Layer 0: {f['layer0_status']}"), (9, f["note"])]
    lines += [(9, f"  {k}: {json.dumps(v)}") for k, v in f["gate"]]
    lines += [(9, ""), (12, "Series")]
    lines += [(9, f"  {r.get('series')} [{r.get('unit')}] = {r.get('value')}  class={r.get('epistemic_class')}  "
                  f"envelope={r.get('envelope_id')}  sealed={r['sealed']}") for r in f["series"]]
    lines += [(9, ""), (12, "Epistemic summary")] + [(9, f"  {k}: {v}") for k, v in f["summary"]]
    lines += [(9, ""), (12, "PDIL rules (evaluated by adam slice only)")] + [(9, f"  {n}") for n in f["rules"]]
    lines += [(9, ""), (12, "Build inputs (sha256)")]
    for path, digest in f["inputs"]:
        lines += [(8, f"  {path}"), (8, f"    {digest}")]
    return lines


def render_pdf(kit: dict, page_w: int = 612, page_h: int = 792, margin: int = 54) -> bytes:
    """Minimal PDF 1.4 (Helvetica, US Letter): no dates, no IDs, fixed object order."""
    pages, current, y = [], [], page_h - margin
    for size, text in _pdf_lines(_facts(kit)):
        lead = size + 4
        if y - lead < margin:
            pages.append(current)
            current, y = [], page_h - margin
        y -= lead
        current.append(f"BT /F1 {size} Tf {margin} {y} Td ({_pdf_text(text)}) Tj ET")
    pages.append(current)
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            f"<< /Title ({_pdf_text(_facts(kit)['title'])}) /Producer ({_pdf_text(GENERATOR)}) >>"]
    kids = []
    for ops in pages:
        stream = "\n".join(ops).encode("ascii")
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode('ascii')}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w} {page_h}] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objs)} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for num, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n{body}\nendobj\n".encode("ascii")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii")
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode("ascii")
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    return bytes(out)


def build(kit_dir: Path) -> dict[str, bytes]:
    kit = load_kit(kit_dir)
    files = {f"{kit['stem']}.html": render_html(kit), f"{kit['stem']}.pdf": render_pdf(kit)}
    files["BUILD_SHA256SUMS"] = "".join(f"{_sha(data)}  {name}\n" for name, data in sorted(files.items())).encode()
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kit", type=Path, default=DEFAULT_KIT, help="acceptance kit directory")
    parser.add_argument("--check", action="store_true", help="fail if the committed build differs from a rebuild")
    args = parser.parse_args(argv)
    if Path(os.environ.get("ADAM_HALT_FILE") or REPO_ROOT / ".adam_halt").exists():
        print("build_market_mayhem: HOLD — kill latch set", file=sys.stderr)
        return HOLD
    if sys.version_info[:2] != PINNED_PYTHON:
        print(f"build_market_mayhem: HOLD — pinned toolchain is Python {'.'.join(map(str, PINNED_PYTHON))}, "
              f"running {sys.version.split()[0]}", file=sys.stderr)
        return HOLD
    try:
        files = build(args.kit)
    except (BuildError, OSError, ValueError, KeyError) as exc:
        print(f"build_market_mayhem: FAIL — {exc}", file=sys.stderr)
        return FAIL
    out = args.kit / "rendered"
    stale = [n for n, data in files.items() if not (out / n).is_file() or (out / n).read_bytes() != data]
    extra = sorted(p for p in out.glob("*") if p.name not in files) if out.is_dir() else []
    if args.check:
        for name in stale:
            print(f"build_market_mayhem: stale or missing {_rel(out / name)}", file=sys.stderr)
        for path in extra:
            print(f"build_market_mayhem: obsolete {_rel(path)}", file=sys.stderr)
        stale += [p.name for p in extra]
        print(files["BUILD_SHA256SUMS"].decode(), end="")
        print(f"build_market_mayhem: {'FAIL' if stale else 'PASS'} (--check)")
        return FAIL if stale else 0
    out.mkdir(exist_ok=True)
    for name in stale:
        (out / name).write_bytes(files[name])
    for path in extra:
        print(f"build_market_mayhem: obsolete {_rel(path)} (left in place; remove it before --check)",
              file=sys.stderr)
    print(files["BUILD_SHA256SUMS"].decode(), end="")
    print(f"build_market_mayhem: wrote {len(stale)} of {len(files)} file(s) to {_rel(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
