#!/usr/bin/env python3
"""Audit every HTML file in showcase/ and emit deprecation & consolidation manifests.

Classifies every showcase/*.html into:
  - KEEP_FLAGSHIP   : The 10 canonical AFOS institutional surfaces
  - KEEP_TERMINAL   : The 8 curated interactive standalone tools retained for console.html
  - CONVERT_TO_DATA : Legacy Market Mayhem, Fortress & Hunt, Credit Dossier & briefing HTMLs
                      whose structured content is extracted into data/publications/
  - BURN_LEGACY     : Duplicates, stale v21-v26 drafts, and fragmented sprawl excluded from _site/

Outputs:
  - docs/showcase_deprecation_manifest.json
  - docs/SHOWCASE_DEPRECATION.md
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SHOWCASE_DIR = REPO_ROOT / "showcase"
OUT_JSON = REPO_ROOT / "docs" / "showcase_deprecation_manifest.json"
OUT_MD = REPO_ROOT / "docs" / "SHOWCASE_DEPRECATION.md"

KEEP_FLAGSHIP: tuple[str, ...] = (
    "index.html",
    "architecture.html",
    "domains.html",
    "benchmarks.html",
    "pipeline.html",
    "governance.html",
    "workflows.html",
    "publications.html",
    "console.html",
    "quickstart.html",
)

KEEP_TERMINALS: dict[str, dict[str, str]] = {
    "credit_architect.html": {
        "title": "Credit Risk Architect Workbench",
        "category": "Credit Risk",
        "maturity": "CORE",
        "summary": "Interactive leveraged credit underwriting, covenant headroom, and structural waterfall desk.",
    },
    "command_center_v30_1.html": {
        "title": "ADAM v30.1 Sovereign Command Center",
        "category": "Operator Console",
        "maturity": "CORE",
        "summary": "Multi-agent operational telemetry, routing state, and kill-latch governance panel.",
    },
    "sovereign_dashboard.html": {
        "title": "Sovereign Risk & Macro Dashboard",
        "category": "Macro & World Model",
        "maturity": "CORE",
        "summary": "Cross-asset sovereign curves, macro regime gauges, and tail-shock surveillance.",
    },
    "mission_control.html": {
        "title": "Neural Swarm Mission Control",
        "category": "Swarm Telemetry",
        "maturity": "BETA",
        "summary": "System 1 / System 2 execution trace monitor and pheromone packet inspector.",
    },
    "analyst_os_vCredit.html": {
        "title": "Credit Analyst OS Terminal",
        "category": "Credit Risk",
        "maturity": "CORE",
        "summary": "Obligor financial statement, spread dispersion, and recovery analytics workspace.",
    },
    "market_mayhem_dashboard.html": {
        "title": "Market Mayhem Live Telemetry",
        "category": "Publications & Signals",
        "maturity": "BETA",
        "summary": "Interactive Market Mayhem regime tracker, breadth signals, and volatility triggers.",
    },
    "13f_tracker.html": {
        "title": "Institutional 13F Conviction Tracker",
        "category": "Positioning",
        "maturity": "BETA",
        "summary": "Quarterly hedge fund & institutional 13F overlap and crowded-trade monitor.",
    },
    "sentinel_dashboard.html": {
        "title": "2LoD Sentinel Surveillance Console",
        "category": "Governance & 2LoD",
        "maturity": "CORE",
        "summary": "Independent second-line oversight, covenant breach alerts, and provenance audit trail.",
    },
}

CONVERT_PATTERNS = re.compile(
    r"(market_mayhem|fortress_hunt|credit_risk|credit_memo|deep_dive|year_in_review|"
    r"daily_briefing|quarterly|outlook|convergence_fiscal|software_industry|equity_research|"
    r"counterfactual|newsletter|lulu_deep_dive|alphabet_inc)",
    re.IGNORECASE,
)


def extract_title(html_file: Path) -> str:
    try:
        head = html_file.read_text(encoding="utf-8", errors="ignore")[:4096]
        m = re.search(r"<title>(.*?)</title>", head, re.IGNORECASE | re.DOTALL)
        if m:
            cleaned = re.sub(r"\s+", " ", m.group(1)).strip()
            if cleaned:
                return cleaned[:140]
    except OSError:
        pass
    return html_file.stem.replace("_", " ").replace("-", " ").title()


def classify_file(rel_name: str, html_file: Path) -> tuple[str, str]:
    if rel_name in KEEP_FLAGSHIP:
        return "KEEP_FLAGSHIP", "Canonical institutional AFOS surface"
    if rel_name in KEEP_TERMINALS:
        return "KEEP_TERMINAL", f"Curated interactive terminal ({KEEP_TERMINALS[rel_name]['category']})"

    size = html_file.stat().st_size
    if size < 400:
        return "BURN_LEGACY", "Stub or empty HTML (<400 bytes)"

    # Detect duplicate lowercase/uppercase pairs or stale versioned drafts
    lower = rel_name.lower()
    if any(tok in lower for tok in ("v21", "v22", "v23", "v24", "v25", "v26", "old_", "backup", "test_", "copy", "draft", "index_v")):
        return "BURN_LEGACY", "Stale legacy versioned draft (v21-v26)"

    if CONVERT_PATTERNS.search(rel_name):
        return "CONVERT_TO_DATA", "Editorial dispatch/dossier extracted into data/publications/"

    return "BURN_LEGACY", "Fragmented legacy page superseded by 10 canonical surfaces + console"


def run_audit() -> dict[str, Any]:
    files = sorted(SHOWCASE_DIR.glob("*.html"), key=lambda p: p.name)
    buckets: dict[str, list[dict[str, Any]]] = {
        "KEEP_FLAGSHIP": [],
        "KEEP_TERMINAL": [],
        "CONVERT_TO_DATA": [],
        "BURN_LEGACY": [],
    }
    seen_lower: set[str] = set()

    for f in files:
        name = f.name
        lower = name.lower()
        bucket, reason = classify_file(name, f)
        # Demote case-insensitive duplicates (e.g. 1987-10-23_Market_Mayhem vs 1987-10-23_market_mayhem)
        if lower in seen_lower and bucket not in ("KEEP_FLAGSHIP", "KEEP_TERMINAL"):
            bucket = "BURN_LEGACY"
            reason = "Case-insensitive filename duplicate"
        seen_lower.add(lower)

        raw = f.read_bytes()
        entry: dict[str, Any] = {
            "filename": name,
            "source_path": f"showcase/{name}",
            "title": extract_title(f),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()[:16],
            "bucket": bucket,
            "reason": reason,
        }
        if name in KEEP_TERMINALS:
            entry.update(KEEP_TERMINALS[name])
        buckets[bucket].append(entry)

    # Also record expected flagship pages that may not exist on disk yet before Phase 2
    existing_flagship = {e["filename"] for e in buckets["KEEP_FLAGSHIP"]}
    for name in KEEP_FLAGSHIP:
        if name not in existing_flagship:
            buckets["KEEP_FLAGSHIP"].append(
                {
                    "filename": name,
                    "source_path": f"showcase/{name}",
                    "title": f"AFOS Canonical: {name}",
                    "bytes": 0,
                    "sha256": "pending",
                    "bucket": "KEEP_FLAGSHIP",
                    "reason": "Canonical institutional AFOS surface (staged in Phase 2)",
                }
            )
    buckets["KEEP_FLAGSHIP"].sort(key=lambda e: KEEP_FLAGSHIP.index(e["filename"]))

    counts = {k: len(v) for k, v in buckets.items()}
    manifest = {
        "schema_version": "1.0.0",
        "source_dir": "showcase/",
        "total_scanned_html": len(files),
        "counts": counts,
        "buckets": buckets,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    md_lines = [
        "# Showcase HTML Deprecation & Consolidation Audit",
        "",
        "Generated deterministically by `scripts/audit_showcase_html.py`. Only `KEEP_FLAGSHIP`, `KEEP_TERMINAL`, compiled `publications/`, `assets/`, and `data/` are deployed to `_site/`.",
        "",
        "## Classification Summary",
        "",
        "| Bucket | Count | Deployment Action |",
        "| :--- | ---: | :--- |",
        f"| `KEEP_FLAGSHIP` | **{counts['KEEP_FLAGSHIP']}** | Deployed as the 10 canonical AFOS institutional surfaces |",
        f"| `KEEP_TERMINAL` | **{counts['KEEP_TERMINAL']}** | Retained interactive terminals linked from `console.html` & `site_map.json` |",
        f"| `CONVERT_TO_DATA` | **{counts['CONVERT_TO_DATA']}** | Structured metadata/content extracted into `data/publications/` |",
        f"| `BURN_LEGACY` | **{counts['BURN_LEGACY']}** | Excluded from live `_site/` deployment (preserved read-only in git) |",
        "",
        f"**Total top-level `showcase/*.html` scanned:** {len(files)}",
        "",
        "## Retained Interactive Terminals (`KEEP_TERMINAL`)",
        "",
        "| File | Title | Category | Maturity |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for t in buckets["KEEP_TERMINAL"]:
        md_lines.append(f"| `{t['filename']}` | {t['title']} | {t.get('category', 'Terminal')} | `{t.get('maturity', 'BETA')}` |")

    md_lines += [
        "",
        "## Canonical Institutional Surfaces (`KEEP_FLAGSHIP`)",
        "",
        *[f"- `showcase/{e['filename']}` — {e['title']}" for e in buckets["KEEP_FLAGSHIP"]],
        "",
        f"## Migrated / Converted Editorial Candidates (`CONVERT_TO_DATA` — showing first 30 of {counts['CONVERT_TO_DATA']})",
        "",
        *[f"- `{e['filename']}` — {e['title']}" for e in buckets["CONVERT_TO_DATA"][:30]],
        "",
        f"## Burned Legacy Sprawl (`BURN_LEGACY` — {counts['BURN_LEGACY']} files excluded from `_site/`)",
        "",
        "Full machine-readable inventory: `docs/showcase_deprecation_manifest.json`.",
        "",
    ]
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")
    return manifest


def main() -> None:
    manifest = run_audit()
    c = manifest["counts"]
    print(f"Showcase HTML Audit complete (scanned {manifest['total_scanned_html']} files):")
    print(f"  KEEP_FLAGSHIP   : {c['KEEP_FLAGSHIP']}")
    print(f"  KEEP_TERMINAL   : {c['KEEP_TERMINAL']}")
    print(f"  CONVERT_TO_DATA : {c['CONVERT_TO_DATA']}")
    print(f"  BURN_LEGACY     : {c['BURN_LEGACY']}")
    print(f"Wrote {OUT_JSON.relative_to(REPO_ROOT)} and {OUT_MD.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
