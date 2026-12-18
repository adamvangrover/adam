"""scripts/build_pages_site.py: launchpad at the Pages root, link safety, kill latch, and rebase checks."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_pages_site", ROOT / "scripts" / "build_pages_site.py")
site = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(site)

LAUNCHPAD = """<a href="./showcase/index.html">g</a><a href="https://github.com/x">gh</a><a href="./">home</a>
<script>
const REPO_PAGES = [
  { id: "a", title: "A", category: "c", path: "public/app.html", live: true },
  { id: "b", title: "B", category: "c", path: "src/secret.py", live: false }
];
const omniIndex = [{"t": "Doc", "u": "docs/page.html"}];
const KIT_GATE = { status: "HOLD", prov: "reports/market_mayhem/2026-11-25/kit.prov.json" };
</script>"""


def test_layout_keeps_legacy_urls_and_puts_launchpad_at_root(tmp_path):
    out = tmp_path / "site"
    skip_npm = (ROOT / "analytical-os-template" / "dist").is_dir()
    site_map, dossiers = site.build(ROOT, out, skip_npm=skip_npm, legacy_showcase_root=True, deterministic=True)
    assert dossiers
    assert (out / "index.html").is_file()
    assert (out / "site_map.json").is_file()
    assert (out / "showcase" / "index.html").is_file()
    assert (out / "adam_os_v31_1_portal.html").is_file()
    assert site_map["basePath"] == "/adam/"


def test_source_only_links_and_external_urls_are_not_published(tmp_path):
    links = site.local_links(LAUNCHPAD)
    assert "src/secret.py" not in links
    assert not any(":" in link for link in links)
    assert "public/app.html" in links


def test_broken_launchpad_link_is_reported(tmp_path):
    (tmp_path / "index.html").write_text('<a href="public/missing.html">missing</a>', encoding="utf-8")
    (tmp_path / "site_map.json").write_text('{"items": [], "featured": {}}', encoding="utf-8")
    (tmp_path / "eval_traces.json").write_text('{"records": []}', encoding="utf-8")
    try:
        site.run_path_safety_pass(tmp_path, {"items": [], "featured": {}}, check_existence=True)
    except ValueError as exc:
        assert "public/missing.html" in str(exc)
    else:
        raise AssertionError("Expected ValueError for broken link")


def test_real_launchpad_links_all_resolve_in_repo():
    links = site.local_links((ROOT / "index.html").read_text(encoding="utf-8"))
    assert "reports/market_mayhem/2026-11-25/market_mayhem_2026_11_25.prov.json" in links
    assert [link for link in links if not (ROOT / link).exists()] == []


def test_kill_latch_holds(tmp_path, monkeypatch):
    latch = tmp_path / "halt"
    latch.write_text("", encoding="utf-8")
    monkeypatch.setenv("ADAM_HALT_FILE", str(latch))
    assert site.main(["--out", str(tmp_path / "site")]) == site.HOLD
    assert not (tmp_path / "site").exists()


def test_output_inside_repo_must_be_site_dir(tmp_path):
    repo = tmp_path / "repo"
    (repo / "showcase").mkdir(parents=True)
    for out in (repo / "showcase", repo, tmp_path):
        try:
            site._validate_out_dir(repo, out)
        except ValueError:
            pass
        else:
            raise AssertionError(f"_validate_out_dir accepted {out}")
    assert site._validate_out_dir(repo, repo / "_site") == (repo / "_site").resolve()


def test_standalone_issue_reports_are_published():
    page = ROOT / "public" / "market-mayhem" / "index.html"
    files = re.findall(r'"file": "\.\./\.\./([^"]+)"', page.read_text(encoding="utf-8"))
    assert files
    copy_roots = {src for src, _ in site.COPY_DIRS} | {"reports", "exports", "showcase", "public"}
    assert [f for f in files if not ((ROOT / f).is_file() and any(f.startswith(t + "/") for t in copy_roots))] == []


def test_mirrored_public_subdir_keeps_root_and_sibling_targets(tmp_path):
    page = tmp_path / "market-mayhem" / "index.html"
    page.parent.mkdir()
    page.write_text('<a href="../../showcase/a.html"></a><a href="../adam-research/index.html"></a>'
                    '<a href="./local.html"></a>', encoding="utf-8")
    site._rebase_mirrored_public_subdir(tmp_path, "market-mayhem")
    assert page.read_text(encoding="utf-8") == ('<a href="../showcase/a.html"></a>'
                                                '<a href="../public/adam-research/index.html"></a>'
                                                '<a href="./local.html"></a>')
