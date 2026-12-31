"""Unit tests for scripts/ingest_dropin.py and Sovereign AI IPO terminal artifacts.

Covers:
- HTML safety validation via stdlib HTMLParser (rejects onclick, javascript:, iframe,
  external scripts, eval; accepts clean standalone HTML).
- Bad JSON shard schema rejection (missing bitemporal fields, invalid timestamps,
  editorial tag leaked into canonical_epistemic_tag).
- Path confinement (rejects ../ traversal and paths outside repo root).
- POSIX + AFOS parity SHA-256 and W3C PROV-O JSON-LD stamping.
- Cadence registration (daily, weekly, quarterly) & site_map.json integration.
- Kill latch (.adam_halt -> exit 2 HOLD).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import build_pages_site as bps
from scripts import ingest_dropin as idrop

REPO_ROOT = Path(__file__).resolve().parents[2]

VALID_HTML = """<!DOCTYPE html>
<html lang="en" data-skin="obsidian" data-afos-tag="LIVE_OBSERVED" data-editorial-tag="[OBSERVED]">
<head>
  <meta charset="UTF-8">
  <title>Weekly Test Terminal</title>
</head>
<body>
  <main><h1>Weekly Test Terminal</h1></main>
  <script>console.log("offline ok");</script>
</body>
</html>
"""

VALID_SHARD = {
    "shard_id": "test_ai_ipos_v1",
    "schema_version": "afos-bitemporal-v1.0",
    "jsonLogic_version": "pdil_v30.next.2026-11-25",
    "as_of_time": "2026-12-24T21:00:00Z",
    "known_at_time": "2026-12-30T20:10:00Z",
    "canonical_epistemic_tag": "LIVE_OBSERVED",
    "epistemic_tag": "[OBSERVED]",
    "listed_2026": [{"ticker": "ANT", "issuer": "Anthropic, PBC", "base_proceeds_usd_b": 81.34}],
}


def test_html_safety_accepts_clean_standalone_html() -> None:
    errors, meta = idrop.validate_html_safety(VALID_HTML)
    assert errors == []
    assert meta["title"] == "Weekly Test Terminal"
    assert meta["canonical_epistemic_tag"] == "LIVE_OBSERVED"
    assert meta["editorial_tag"] == "[OBSERVED]"


@pytest.mark.parametrize(
    "bad_html,expected_substr",
    [
        (
            '<html><head><title>Bad</title></head><body><main><button onclick="alert(1)">x</button></main></body></html>',
            "Inline event handler",
        ),
        (
            '<html><head><title>Bad</title></head><body><main><a href="javascript:alert(1)">x</a></main></body></html>',
            "Dangerous URI scheme",
        ),
        (
            '<html><head><title>Bad</title></head><body><main><iframe src="x"></iframe></main></body></html>',
            "Forbidden HTML tag <iframe>",
        ),
        (
            '<html><head><title>Bad</title><script src="https://evil.example/a.js"></script></head><body><main>x</main></body></html>',
            "External script dependency",
        ),
        (
            '<html><head><title>Bad</title></head><body><main>x</main><script>eval("1+1")</script></body></html>',
            "unsafe dynamic eval()",
        ),
        (
            '<html><head><title>Bad</title></head><body data-afos-tag="[OBSERVED]"><main>x</main></body></html>',
            "Invalid canonical data-afos-tag",
        ),
        (
            "<html><head><title>No Main</title></head><body><div>missing landmark</div></body></html>",
            "Missing HTML5 <main>",
        ),
    ],
)
def test_html_safety_rejects_unsafe_constructs(bad_html: str, expected_substr: str) -> None:
    errors, _ = idrop.validate_html_safety(bad_html)
    assert any(expected_substr in err for err in errors), f"Expected {expected_substr!r} in {errors}"


def test_bad_json_schema_rejected() -> None:
    # Missing required bitemporal fields & data list
    errs = idrop.validate_shard_json({"shard_id": "only_id"})
    assert any("as_of_time" in e for e in errs)
    assert any("known_at_time" in e for e in errs)
    assert any("non-empty data list" in e for e in errs)

    # Editorial tag leaked into canonical_epistemic_tag
    leaked = {**VALID_SHARD, "canonical_epistemic_tag": "[OBSERVED]"}
    errs2 = idrop.validate_shard_json(leaked)
    assert any("Invalid canonical_epistemic_tag" in e for e in errs2)

    # Invalid ISO-8601 timestamp
    bad_ts = {**VALID_SHARD, "as_of_time": "Dec 30 2026"}
    errs3 = idrop.validate_shard_json(bad_ts)
    assert any("Invalid ISO-8601" in e for e in errs3)


def test_path_confinement_blocks_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="traversal"):
        idrop.resolve_confined_path(tmp_path, "../outside.html")
    outside = tmp_path.parent / "escaped.html"
    with pytest.raises(ValueError, match="escapes"):
        idrop.resolve_confined_path(tmp_path, outside)


def test_ingest_html_and_json_cadence_registration_and_parity(tmp_path: Path) -> None:
    # 1. Drop an HTML terminal into repo root and ingest into weekly cadence
    drop_html = tmp_path / "My AI IPO Terminal.html"
    drop_html.write_text(VALID_HTML, encoding="utf-8")

    rc = idrop.main(["--repo-root", str(tmp_path), "--cadence", "weekly", "--skip-build", "My AI IPO Terminal.html"])
    assert rc == idrop.PASS
    assert not drop_html.exists()

    archived_html = tmp_path / "data" / "publications" / "html" / "my-ai-ipo-terminal.html"
    prov_sidecar = tmp_path / "data" / "publications" / "html" / "my-ai-ipo-terminal.prov.jsonld"
    assert archived_html.is_file()
    assert prov_sidecar.is_file()

    # Check dual SHA-256 parity matches actual archived file bytes
    raw_bytes = archived_html.read_bytes()
    expected_posix = hashlib.sha256(raw_bytes).hexdigest()
    expected_afos = hashlib.sha256(raw_bytes.decode("utf-8").replace("\r\n", "\n").strip().encode("utf-8")).hexdigest()
    prov = json.loads(prov_sidecar.read_text(encoding="utf-8"))
    assert prov["digests"]["artifact_posix_sha256"] == expected_posix
    assert prov["digests"]["artifact_afos_parity_sha256"] == expected_afos
    assert "as_of_time" in prov and "known_at_time" in prov

    # 2. Drop a JSON shard into dropin/ and ingest into daily cadence
    dropin_dir = tmp_path / "dropin"
    dropin_dir.mkdir()
    drop_json = dropin_dir / "daily_ai_shard.json"
    drop_json.write_text(json.dumps(VALID_SHARD), encoding="utf-8")

    rc2 = idrop.main(["--repo-root", str(tmp_path), "--cadence", "daily", "--skip-build"])
    assert rc2 == idrop.PASS
    assert not drop_json.exists()

    archived_shard = tmp_path / "workstation" / "shards" / "daily_ai_shard.json"
    manifest = tmp_path / "workstation" / "shards" / "manifest.sha256"
    assert archived_shard.is_file()
    assert manifest.is_file()
    shard_sha = hashlib.sha256(archived_shard.read_bytes()).hexdigest()
    assert f"{shard_sha}  daily_ai_shard.json" in manifest.read_text(encoding="utf-8")

    # 3. Verify cadence_registry.json and site_map.json cadence wiring
    reg = json.loads((tmp_path / "data" / "publications" / "cadence_registry.json").read_text(encoding="utf-8"))
    assert reg["cadences"]["weekly"][0]["slug"] == "my-ai-ipo-terminal"
    assert reg["cadences"]["weekly"][0]["url"] == "/adam/publications/my-ai-ipo-terminal.html"
    assert reg["cadences"]["daily"][0]["slug"] == "daily-ai-shard"

    out_site = tmp_path / "_site"
    (out_site / "publications").mkdir(parents=True)
    (out_site / "publications" / "my-ai-ipo-terminal.html").write_bytes(raw_bytes)
    site_map = bps.generate_site_map(out_site, [], epoch=1765411200, cadence_registry=reg)
    assert site_map["cadences"]["weekly"][0]["path"] == "publications/my-ai-ipo-terminal.html"
    matched = [it for it in site_map["items"] if it["path"] == "publications/my-ai-ipo-terminal.html"]
    assert matched and matched[0]["cadence"] == "weekly"


def test_kill_latch_holds_ingest(tmp_path: Path) -> None:
    (tmp_path / ".adam_halt").write_text("halt\n", encoding="utf-8")
    (tmp_path / "sample.html").write_text(VALID_HTML, encoding="utf-8")
    rc = idrop.main(["--repo-root", str(tmp_path), "--cadence", "quarterly", "--skip-build", "sample.html"])
    assert rc == idrop.HOLD


def test_sovereign_ai_ipo_terminal_and_shard_pass_dropin_safety_and_parity() -> None:
    terminal_path = REPO_ROOT / "data" / "publications" / "html" / "ai-ipos-2026-sovereign-terminal.html"
    shard_path = REPO_ROOT / "workstation" / "shards" / "ai_ipos_2026.json"
    assert terminal_path.is_file()
    assert shard_path.is_file()

    html_text = terminal_path.read_text(encoding="utf-8")
    errors, meta = idrop.validate_html_safety(html_text)
    assert errors == [], f"Sovereign terminal safety errors: {errors}"
    assert meta["has_jsonld"] is True
    assert meta["canonical_epistemic_tag"] == "LIVE_OBSERVED"

    shard_data = json.loads(shard_path.read_text(encoding="utf-8"))
    assert idrop.validate_shard_json(shard_data) == []
    assert len(shard_data["listed_2026"]) == 9
    assert any(r["ticker"] == "INIO" for r in shard_data["listed_2026"])
    assert any(p["issuer"] == "Anduril" and p["epistemic_tag"] == "[PENDING]" for p in shard_data["pipeline_2027"])


def _write_minimal_docx(path: Path, paragraphs: list[str]) -> None:
    import zipfile

    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)


def _write_minimal_xlsx(path: Path, rows: list[list[str]]) -> None:
    import zipfile

    strings: list[str] = []
    str_idx: dict[str, int] = {}
    row_xml_parts: list[str] = []
    for r_i, row in enumerate(rows, start=1):
        cells: list[str] = []
        for c_i, val in enumerate(row):
            col_letter = chr(ord("A") + c_i)
            if val not in str_idx:
                str_idx[val] = len(strings)
                strings.append(val)
            cells.append(f'<c r="{col_letter}{r_i}" t="s"><v>{str_idx[val]}</v></c>')
        row_xml_parts.append(f'<row r="{r_i}">{"".join(cells)}</row>')
    sst_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        + "".join(f"<si><t>{s}</t></si>" for s in strings)
        + "</sst>"
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(row_xml_parts)}</sheetData></worksheet>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", sst_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def _write_minimal_pptx(path: Path, slides: list[list[str]]) -> None:
    import zipfile

    with zipfile.ZipFile(path, "w") as zf:
        for idx, lines in enumerate(slides, start=1):
            t_xml = "".join(f"<a:t>{line}</a:t>" for line in lines)
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f"<p:cSld><p:spTree><p:sp><p:txBody><a:p>{t_xml}</a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml)


def test_multiformat_documents_auto_wrap_and_register(tmp_path: Path) -> None:
    # Markdown
    (tmp_path / "credit-brief.md").write_text("# Credit Brief\n\n- Leverage: 4.2x\n", encoding="utf-8")
    # Plain text
    (tmp_path / "rates-note.txt").write_text("US 10Y: 5.03%\nERP: -40 bps\n", encoding="utf-8")
    # CSV
    (tmp_path / "ipo-comps.csv").write_text("Ticker,Issuer,Return\nANT,Anthropic,+89.3%\n", encoding="utf-8")
    # DOCX
    _write_minimal_docx(tmp_path / "ic-memo.docx", ["IC Memo Q4", "All figures verified."])
    # XLSX
    _write_minimal_xlsx(tmp_path / "model.xlsx", [["Issuer", "Debt"], ["ANT", "0.0"]])
    # PPTX
    _write_minimal_pptx(tmp_path / "deck.pptx", [["Slide One Title", "Key Takeaway"], ["Slide Two", "Risk Matrix"]])
    # PDF (valid %PDF-1.4 header)
    (tmp_path / "filing.pdf").write_bytes(b"%PDF-1.4\n1 0 obj <<>> endobj\n%%EOF\n")

    files = [
        "credit-brief.md",
        "rates-note.txt",
        "ipo-comps.csv",
        "ic-memo.docx",
        "model.xlsx",
        "deck.pptx",
        "filing.pdf",
    ]
    rc = idrop.main(["--repo-root", str(tmp_path), "--cadence", "weekly", "--skip-build", *files])
    assert rc == idrop.PASS

    for fname in files:
        assert not (tmp_path / fname).exists(), f"{fname} should have been moved from root"

    slugs = ["credit-brief", "rates-note", "ipo-comps", "ic-memo", "model", "deck", "filing"]
    for slug in slugs:
        wrapped = tmp_path / "data" / "publications" / "html" / f"{slug}.html"
        sidecar = tmp_path / "data" / "publications" / "html" / f"{slug}.prov.jsonld"
        assert wrapped.is_file(), f"Missing wrapped HTML for {slug}"
        assert sidecar.is_file(), f"Missing PROV-O sidecar for {slug}"
        html_text = wrapped.read_text(encoding="utf-8")
        errs, meta = idrop.validate_html_safety(html_text)
        assert errs == [], f"Wrapped HTML for {slug} failed safety: {errs}"
        assert meta["canonical_epistemic_tag"] == "LIVE_OBSERVED"
        assert 'data-theme="obsidian"' in html_text

    # Spot-check extracted content inside wrappers
    assert "Anthropic" in (tmp_path / "data" / "publications" / "html" / "ipo-comps.html").read_text(encoding="utf-8")
    assert "IC Memo Q4" in (tmp_path / "data" / "publications" / "html" / "ic-memo.html").read_text(encoding="utf-8")
    assert "Slide One Title" in (tmp_path / "data" / "publications" / "html" / "deck.html").read_text(encoding="utf-8")
    assert (tmp_path / "data" / "publications" / "files" / "filing" / "filing.pdf").is_file()

    reg = json.loads((tmp_path / "data" / "publications" / "cadence_registry.json").read_text(encoding="utf-8"))
    registered_slugs = {item["slug"] for item in reg["cadences"]["weekly"]}
    assert set(slugs).issubset(registered_slugs)


def test_multiformat_rejects_bad_pdf_and_malicious_svg_and_bad_png(tmp_path: Path) -> None:
    # Bad PDF header
    (tmp_path / "fake.pdf").write_bytes(b"NOT_A_PDF_HEADER")
    assert idrop.main(["--repo-root", str(tmp_path), "--cadence", "daily", "--skip-build", "fake.pdf"]) == idrop.FAIL

    # Malicious SVG containing <script>
    bad_svg = '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script><rect width="10" height="10"/></svg>'
    (tmp_path / "evil.svg").write_text(bad_svg, encoding="utf-8")
    assert idrop.main(["--repo-root", str(tmp_path), "--cadence", "daily", "--skip-build", "evil.svg"]) == idrop.FAIL

    # Bad PNG magic bytes
    (tmp_path / "bogus.png").write_bytes(b"JPEG_OR_GARBAGE")
    assert idrop.main(["--repo-root", str(tmp_path), "--cadence", "daily", "--skip-build", "bogus.png"]) == idrop.FAIL


def test_clean_svg_and_png_register_in_media_manifest(tmp_path: Path) -> None:
    good_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="40"/></svg>'
    (tmp_path / "architecture-badge.svg").write_text(good_svg, encoding="utf-8")
    # Valid minimal PNG header + IHDR bytes
    good_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    (tmp_path / "hero-card.png").write_bytes(good_png)

    rc = idrop.main(
        ["--repo-root", str(tmp_path), "--cadence", "quarterly", "--skip-build", "architecture-badge.svg", "hero-card.png"]
    )
    assert rc == idrop.PASS
    assert (tmp_path / "assets" / "media" / "svg" / "architecture-badge.svg").is_file()
    assert (tmp_path / "assets" / "media" / "editorial" / "hero-card.png").is_file()

    manifest = json.loads((tmp_path / "assets" / "media" / "manifest.json").read_text(encoding="utf-8"))
    slugs = {a["slug"] for a in manifest["items"]}
    assert "architecture-badge" in slugs
    assert "hero-card" in slugs


def test_preseeded_starter_publications_exist_and_pass_safety() -> None:
    for slug in ("2026-2027-ai-ipo-synthesis", "ai-ipos-2026-comps", "daily-sovereign-rates-note"):
        p = REPO_ROOT / "data" / "publications" / "html" / f"{slug}.html"
        assert p.is_file(), f"Missing pre-seeded publication: {p}"
        errs, _ = idrop.validate_html_safety(p.read_text(encoding="utf-8"))
        assert errs == [], f"Pre-seeded publication {slug} failed safety: {errs}"

