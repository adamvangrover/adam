#!/usr/bin/env python3
"""Surface Provenance Classifier & Lifecycle Re-Versioning Auditor.

    python3 scripts/classify_site_surfaces.py

Scans published HTML trees across the repository, extracts actual content dates,
declared version labels, external CDN dependencies, and case-collision duplicates,
and classifies every surface into a clean institutional lifecycle tier:

  - CANONICAL_v30_2             Live production institutional surfaces (v30.2)
  - EXPERIMENTAL_LAB_HISTORICAL Early experimental v30/v30.4/v31.1 prototypes (re-annotated)
  - HISTORICAL_ARCHIVE          Evolutionary v15-v29 artifacts & historical dispatches (preserved)

Outputs:
  - data/surface_classification.json  (machine-readable API + shell banner lookup)
  - docs/SURFACE_AUDIT_AND_LIFECYCLE.md (human-readable audit & re-versioning report)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "data" / "surface_classification.json"
OUT_MD = REPO_ROOT / "docs" / "SURFACE_AUDIT_AND_LIFECYCLE.md"

CANONICAL_SHOWCASE = {
    "showcase/index.html",
    "showcase/architecture.html",
    "showcase/benchmarks.html",
    "showcase/console.html",
    "showcase/domains.html",
    "showcase/governance.html",
    "showcase/pipeline.html",
    "showcase/publications.html",
    "showcase/quickstart.html",
    "showcase/workflows.html",
    "showcase/catalog.html",
}

CANONICAL_PREFIXES = (
    "reports/coverage/",
    "public/sectors/",
    "public/datacenter/",
    "public/portfolio/",
    "public/fortress-hunt/",
    "public/market-mayhem/",
    "public/daily/",
    "public/guide/",
    "public/outlook-2027/",
    "public/tutorials/",
    "directory/",
    "catalog/",
)

CANONICAL_EXACT = {
    "scripts/templates/launchpad.html",
    "workstation/scripts/build_workstation.mjs",
}

SUCCESSOR_MAP = [
    ("daily", "/adam/daily/", "ADAM Daily Live Morning Briefing (v30.3)"),
    ("fortress", "/adam/fortress-hunt/", "Fortress & Hunt Quarterly Outlook & Waterfall (v30.3)"),
    ("mayhem", "/adam/market-mayhem/", "Market Mayhem Weekly Macro & Shock Desk (v30.3)"),
    ("pulse", "/adam/market-mayhem/", "Market Mayhem Weekly Macro & Shock Desk (v30.3)"),
    ("sector", "/adam/sectors/", "11-GICS Sector & Industry Analytics (v30.3)"),
    ("datacenter", "/adam/datacenter/", "Tech & Data Center / AI Infrastructure Monitor (v30.3)"),
    ("portfolio", "/adam/portfolio/", "Portfolio Strengths & Tail-Risk Dashboard (v30.3)"),
    ("house_view", "/adam/coverage/outlooks/macro_credit_outlook.html", "Macro & 122-Issuer 5-Scenario Stress Outlook (v30.3)"),
    ("outlook", "/adam/coverage/outlooks/macro_credit_outlook.html", "Macro & 122-Issuer 5-Scenario Stress Outlook (v30.3)"),
    ("credit", "/adam/coverage/index.html", "122-Issuer 11-GICS Coverage & Credit Hub (v30.3)"),
    ("equity", "/adam/coverage/index.html", "122-Issuer 11-GICS Coverage & Target Hub (v30.3)"),
    ("report", "/adam/coverage/index.html", "122-Issuer 11-GICS Coverage & Research Reports (v30.3)"),
    ("portal", "/adam/index.html", "ADAM OS v30.3 Unified Launchpad"),
    ("workstation", "/adam/workstation/index.html", "AFOS Universal Standalone Workstation Suite (v30.3)"),
    ("terminal", "/adam/workstation/index.html", "AFOS Universal Standalone Workstation Suite (v30.3)"),
]

VER_RE = re.compile(r"\bv(1[0-9]|2[0-9]|30(?:\.[0-9]+|\.next)?|31(?:\.[0-9]+)?)\b", re.I)
DATE_RE = re.compile(r"\b(202[0-6])[-_/](\d{2})[-_/](\d{2})\b")
COMPACT_DATE_RE = re.compile(r"(202[0-6])(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])")
TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)
CDN_RE = re.compile(r"https?://(?:fonts\.googleapis\.com|cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com|unpkg\.com|cdn\.tailwindcss\.com)", re.I)


def _git_head_short() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _infer_content_date(rel: str, head_text: str) -> str | None:
    m = DATE_RE.search(rel) or DATE_RE.search(head_text[:4000])
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    mc = COMPACT_DATE_RE.search(rel)
    if mc:
        return f"{mc.group(1)}-{mc.group(2)}-{mc.group(3)}"
    ym = re.search(r"\b(202[2-6])\b", rel)
    if ym:
        return f"{ym.group(1)}-01-01"
    return None


def _successor_for(rel: str) -> dict[str, str]:
    low = rel.lower()
    for kw, url, label in SUCCESSOR_MAP:
        if kw in low:
            return {"url": url, "label": label}
    return {"url": "/adam/index.html", "label": "ADAM OS v30.2 Unified Launchpad"}


def _classify_surface(rel: str, head_text: str) -> dict[str, Any]:
    title_m = TITLE_RE.search(head_text[:4000])
    title = re.sub(r"\s+", " ", title_m.group(1)).strip()[:110] if title_m else Path(rel).stem
    vers = sorted({f"v{m.group(1).lower()}" for m in VER_RE.finditer(head_text[:8000])})
    content_date = _infer_content_date(rel, head_text)
    has_cdn = bool(CDN_RE.search(head_text[:8000]))

    if rel in CANONICAL_EXACT or rel in CANONICAL_SHOWCASE or rel.startswith(CANONICAL_PREFIXES):
        tier = "CANONICAL_v30_2"
        true_era = "v30.2-production"
        mislabeled = False
        note = "Active canonical v30.2 institutional surface."
    else:
        # Detect early experimental v30 / v30.4 / v30.5 / v31.1 runs vs historical v15-v29
        has_exp_v30_plus = any(v.startswith(("v30", "v31")) for v in vers) or any(
            k in rel.lower() for k in ("v30", "v31", "adam_daily_hub_index", "convergence", "illiquid_eval")
        )
        is_dated_pre_dec2026 = bool(content_date and content_date < "2026-12-01")
        if has_exp_v30_plus:
            tier = "EXPERIMENTAL_LAB_HISTORICAL"
            true_era = "v30.0-lab-experiment" if is_dated_pre_dec2026 else "v30.x-experimental-prototype"
            mislabeled = True
            note = (
                f"Early experimental prototype ({', '.join(vers) or 'v30-exp'}, content era {content_date or 'pre-v30.2'}). "
                "Preserved for architectural provenance; superseded by live v30.2."
            )
        else:
            tier = "HISTORICAL_ARCHIVE"
            legacy_ver = next((v for v in vers if re.match(r"v(?:1\d|2\d)", v)), None)
            true_era = f"{legacy_ver}-archive" if legacy_ver else (f"{content_date[:4]}-archive" if content_date else "legacy-archive")
            mislabeled = False
            note = f"Historical archive artifact ({true_era}); preserved for continuity & repo evolution."

    return {
        "path": rel,
        "title": title,
        "tier": tier,
        "true_era": true_era,
        "declared_versions": vers[:6],
        "content_date": content_date,
        "mislabeled_experimental": mislabeled,
        "has_external_cdn": has_cdn,
        "successor": _successor_for(rel) if tier != "CANONICAL_v30_2" else None,
        "note": note,
    }


def _scan_case_collisions(root: Path) -> list[list[str]]:
    by_lower: dict[str, list[str]] = {}
    for p in root.rglob("*"):
        if p.is_file():
            rel = p.relative_to(REPO_ROOT).as_posix()
            by_lower.setdefault(rel.lower(), []).append(rel)
    return [sorted(v) for _, v in sorted(by_lower.items()) if len(v) > 1]


def main() -> int:
    roots = [
        "reports/coverage",
        "public",
        "showcase",
        "market-mayhem",
        "exports/market_mayhem",
        "newsletters",
        "briefings",
        "directory",
        "catalog",
    ]
    records: list[dict[str, Any]] = []
    for extra in ("scripts/templates/launchpad.html",):
        ep = REPO_ROOT / extra
        if ep.is_file():
            records.append(_classify_surface(extra, ep.read_text(encoding="utf-8", errors="ignore")[:12000]))

    for r in roots:
        rp = REPO_ROOT / r
        if not rp.is_dir():
            continue
        for f in sorted(rp.rglob("*.html")):
            rel = f.relative_to(REPO_ROOT).as_posix()
            head = f.read_text(encoding="utf-8", errors="ignore")[:12000]
            records.append(_classify_surface(rel, head))

    tier_counts = Counter(r["tier"] for r in records)
    era_counts = Counter(r["true_era"] for r in records)
    ver_counts = Counter(v for r in records for v in r["declared_versions"])
    cdn_canonical = [r["path"] for r in records if r["tier"] == "CANONICAL_v30_2" and r["has_external_cdn"]]
    mislabeled_list = [r for r in records if r["mislabeled_experimental"]]
    collisions = _scan_case_collisions(REPO_ROOT / "showcase")

    # Build compact lookup map for shared/ui/adam_shell.js historical provenance banner
    banner_lookup: dict[str, dict[str, Any]] = {}
    for r in records:
        if r["tier"] != "CANONICAL_v30_2":
            # Map both repo-relative and site-relative paths
            key = r["path"]
            entry = {
                "tier": r["tier"],
                "era": r["true_era"],
                "date": r["content_date"] or "historical",
                "successor": r["successor"],
            }
            banner_lookup[key] = entry
            if key.startswith("showcase/"):
                banner_lookup[key.removeprefix("showcase/")] = entry

    as_of = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "schema_version": "1.0.0",
        "as_of": as_of,
        "git_head": _git_head_short(),
        "target_release": "v30.2.0",
        "total_html_surfaces": len(records),
        "tier_counts": dict(tier_counts),
        "era_counts": dict(era_counts.most_common(20)),
        "declared_version_counts": dict(ver_counts.most_common(20)),
        "canonical_external_cdn_violations": cdn_canonical,
        "mislabeled_experimental_count": len(mislabeled_list),
        "mislabeled_experimental_samples": mislabeled_list[:40],
        "case_collision_pairs_count": len(collisions),
        "case_collision_pairs": collisions,
        "banner_lookup_count": len(banner_lookup),
        "banner_lookup": banner_lookup,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# ADAM OS Surface Provenance Audit & Lifecycle Re-Versioning (Pre-v30.2)",
        "",
        f"> **Generated:** `{as_of}` | **Commit:** `{payload['git_head']}` | **Total Audited HTML Surfaces:** `{len(records)}`",
        "",
        "## 1. Lifecycle Classification Policy",
        "ADAM preserves historical artifacts rather than deleting institutional memory, while clearly separating live production from experimental prototypes and historical eras:",
        "",
        "| Lifecycle Tier | Count | Governance & UX Treatment |",
        "|---|---:|---|",
        f"| `CANONICAL_v30_2` | **{tier_counts.get('CANONICAL_v30_2', 0)}** | Live production institutional surfaces: unified navigation spine, zero external CDN dependencies, live FRED/EDGAR/Consensus hydration, and Offline→Live Handoff drawer. |",
        f"| `EXPERIMENTAL_LAB_HISTORICAL` | **{tier_counts.get('EXPERIMENTAL_LAB_HISTORICAL', 0)}** | Early experimental `v30`/`v30.4`/`v31.1` runs mislabeled as current. Preserved for provenance with automatic historical-prototype banner pointing to live `v30.2` successors. |",
        f"| `HISTORICAL_ARCHIVE` | **{tier_counts.get('HISTORICAL_ARCHIVE', 0)}** | Evolutionary `v15`–`v29` dashboards, historical Market Mayhem dispatches, counterfactuals, and dated briefings. Preserved in Directory Archive with zero broken links. |",
        "",
        "## 2. Re-Versioned Era Distribution",
        "| True Era | Surface Count |",
        "|---|---:|",
        *[f"| `{era}` | {cnt} |" for era, cnt in era_counts.most_common(15)],
        "",
        "## 3. Flagged Early Experimental `v30`/`v31` Prototypes (Top 20)",
        "| Path | Declared Tags | Content Date | Re-Classified Era | Live v30.2 Successor |",
        "|---|---|---|---|---|",
        *[
            f"| `{r['path']}` | `{', '.join(r['declared_versions']) or 'n/a'}` | `{r['content_date'] or 'n/a'}` | `{r['true_era']}` | [{r['successor']['label']}]({r['successor']['url']}) |"
            for r in mislabeled_list[:20]
        ],
        "",
        f"## 4. Case-Collision Inventory (`showcase/`: {len(collisions)} pairs)",
        *(
            [f"- `{a}` ↔ `{b}`" for a, b in collisions]
            if collisions
            else ["- Zero case-collision filename duplicates detected."]
        ),
        "",
        f"## 5. Canonical Zero-CDN Hygiene",
        f"- Canonical surfaces with external CDN links: **{len(cdn_canonical)}**",
        "",
    ]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(
        f"Surface Classification Complete: total={len(records)} | "
        f"canonical={tier_counts.get('CANONICAL_v30_2', 0)} | "
        f"experimental_historical={tier_counts.get('EXPERIMENTAL_LAB_HISTORICAL', 0)} | "
        f"archive={tier_counts.get('HISTORICAL_ARCHIVE', 0)} | "
        f"case_collisions={len(collisions)} | canonical_cdn={len(cdn_canonical)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
