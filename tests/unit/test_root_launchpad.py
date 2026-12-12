"""Root launchpad (index.html): every self-contained link must resolve inside the repo."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "index.html"
PDIL = ROOT / "reports/market_mayhem/2026-11-25/pdil_v30_next.json"


def _html() -> str:
    return INDEX.read_text(encoding="utf-8")


def _repo_page_paths(html: str) -> list[str]:
    block = re.search(r"const REPO_PAGES = \[(.*?)\n      \];", html, re.S).group(1)
    return re.findall(r'path: "([^"]+)"', block)


def test_launchpad_is_complete_document():
    html = _html()
    assert html.rstrip().endswith("</html>")
    assert html.count("<script>") == html.count("</script>") == 1


def test_repo_pages_exist():
    paths = _repo_page_paths(_html())
    assert len(paths) >= 10
    assert [p for p in paths if not (ROOT / p).exists()] == []


def test_omni_index_carried_over_and_exists():
    html = _html()
    omni = json.loads(re.search(r"const omniIndex = (\[.*?\]);", html, re.S).group(1))
    legacy = (ROOT / "index_v30_1.html").read_text(encoding="utf-8")
    legacy_urls = {e["u"] for m in re.findall(r"const omniIndex = (\[.*?\]);", legacy, re.S) for e in json.loads(m)}
    assert legacy_urls <= {e["u"] for e in omni}
    assert [e["u"] for e in omni if not (ROOT / e["u"]).exists()] == []


def test_static_links_are_relative_and_exist():
    html = _html()
    hrefs = re.findall(r'href="([^"$]+)"', html)
    assert not [h for h in hrefs if "../" in h]
    local = [h.split("#")[0] for h in hrefs if h.startswith("./") and h != "./"]
    assert [h for h in local if not (ROOT / h[2:]).exists()] == []
    repo_paths = re.findall(r'data-repo-path="([^"]+)"', html)
    assert [p for p in repo_paths if not (ROOT / p).exists()] == []


def test_kit_gate_defaults_to_hold_and_paths_exist():
    html = _html()
    gate = re.search(r"const KIT_GATE = \{(.*?)\};", html, re.S).group(1)
    assert 'status: "HOLD"' in gate
    for path in re.findall(r'(?:kit|readme|prov): "([^"]+)"', gate):
        assert (ROOT / path).exists(), path


def _hy_oas_thresholds(node, out):
    if isinstance(node, dict):
        for op, args in node.items():
            if op == ">=" and isinstance(args, list) and args[0] == {"var": "hy_oas_bps"}:
                out.add(args[1])
            _hy_oas_thresholds(args, out)
    elif isinstance(node, list):
        for item in node:
            _hy_oas_thresholds(item, out)
    return out


def test_pdil_mirror_matches_credit_regime_rule():
    rule = json.loads(PDIL.read_text(encoding="utf-8"))["rules"]["credit_regime_classification"]
    mirror = re.search(r"const PDIL_MIRROR = \{ elevated_hy_oas_bps: (\d+), freeze_hy_oas_bps: (\d+) \};", _html())
    assert {int(mirror.group(1)), int(mirror.group(2))} == _hy_oas_thresholds(rule, set())
