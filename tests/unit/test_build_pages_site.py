"""scripts/build_pages_site.py: launchpad at the Pages root, legacy showcase URLs kept, links verified."""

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


def _repo(tmp: Path, launchpad: str = LAUNCHPAD) -> Path:
    files = {
        "showcase/index.html": "gallery", "showcase/old_report.html": "legacy",
        "public/app.html": "app", "docs/page.html": "doc", "src/secret.py": "x = 1",
        "reports/market_mayhem/2026-11-25/kit.prov.json": "{}",
        "exports/market_mayhem/issue.html": "issue",
        "index.html": launchpad, "index_v30_1.html": '<a href="docs/page.html">d</a>',
    }
    for name, text in files.items():
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp / name).write_text(text, encoding="utf-8")
    return tmp


def test_layout_keeps_legacy_urls_and_puts_launchpad_at_root(tmp_path):
    repo, out = _repo(tmp_path / "repo"), tmp_path / "site"
    assert site.build(repo, out) == []
    assert (out / "index.html").read_text(encoding="utf-8") == LAUNCHPAD
    assert (out / "old_report.html").read_text(encoding="utf-8") == "legacy"
    assert (out / "showcase" / "index.html").read_text(encoding="utf-8") == "gallery"
    for path in ("index_v30_1.html", "public/app.html", "docs/page.html",
                 "reports/market_mayhem/2026-11-25/kit.prov.json", "exports/market_mayhem/issue.html"):
        assert (out / path).is_file(), path


def test_source_only_links_and_external_urls_are_not_published(tmp_path):
    repo, out = _repo(tmp_path / "repo"), tmp_path / "site"
    site.build(repo, out)
    assert not (out / "src").exists()
    assert "src/secret.py" not in site.local_links(LAUNCHPAD)
    assert not any(":" in link for link in site.local_links(LAUNCHPAD))


def test_broken_launchpad_link_is_reported(tmp_path):
    broken = LAUNCHPAD.replace("public/app.html", "public/missing.html")
    assert site.build(_repo(tmp_path / "repo", broken), tmp_path / "site") == ["public/missing.html"]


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
    repo = _repo(tmp_path / "repo")
    for out in (repo / "showcase", repo, tmp_path):
        try:
            site.build(repo, out)
        except ValueError:
            pass
        else:
            raise AssertionError(f"build accepted {out}")
    assert (repo / "showcase" / "index.html").read_text(encoding="utf-8") == "gallery"
    assert site.build(repo, repo / "_site") == []


def test_standalone_issue_reports_are_published():
    page = ROOT / "public" / "market-mayhem" / "index.html"
    files = re.findall(r'"file": "\.\./\.\./([^"]+)"', page.read_text(encoding="utf-8"))
    assert files
    assert [f for f in files if not ((ROOT / f).is_file() and any(f.startswith(t + "/") for t in site.TREES))] == []


def test_mirrored_public_subdir_keeps_root_and_sibling_targets(tmp_path):
    page = tmp_path / "market-mayhem" / "index.html"
    page.parent.mkdir()
    page.write_text('<a href="../../showcase/a.html"></a><a href="../adam-research/index.html"></a>'
                    '<a href="./local.html"></a>', encoding="utf-8")
    site._rebase_mirrored_public_subdir(tmp_path, "market-mayhem")
    assert page.read_text(encoding="utf-8") == ('<a href="../showcase/a.html"></a>'
                                                '<a href="../public/adam-research/index.html"></a>'
                                                '<a href="./local.html"></a>')
