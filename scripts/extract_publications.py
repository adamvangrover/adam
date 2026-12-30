#!/usr/bin/env python3
"""Extract real repo publications (Market Mayhem, Fortress & Hunt, Credit Risk Dossiers)
from newsletters/, briefings/, reports/, and curated showcase/ HTML dispatches into
normalized JSON files under data/publications/.

Stdlib Python 3 only; deterministic SHA-256 hashing over source content.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "publications"

MARKDOWN_SOURCES: list[tuple[str, str, str, list[str], str, float]] = [
    ("newsletters/market_mayhem_20261112.md", "Market Mayhem", "2026-11-12", ["macro", "rates", "credit", "ai-capex"], "PASS", 4.35),
    ("newsletters/market_mayhem_20261107.md", "Market Mayhem", "2026-11-07", ["macro", "volatility", "spreads"], "PASS", 4.28),
    ("newsletters/market_mayhem_20261031.md", "Market Mayhem", "2026-10-31", ["macro", "credit", "liquidity"], "PASS", 4.22),
    ("newsletters/market_mayhem_20261027.md", "Market Mayhem", "2026-10-27", ["macro", "barbell", "treasuries"], "PASS", 4.18),
    ("newsletters/market_mayhem_20260829.md", "Market Mayhem", "2026-08-29", ["macro", "regime-shift", "credit"], "PASS", 4.15),
    ("briefings/fortress_hunt_20261027.md", "Fortress & Hunt", "2026-10-27", ["barbell-75-25", "module-8", "credit"], "PASS", 4.42),
    ("briefings/fortress_hunt_20260828.md", "Fortress & Hunt", "2026-08-28", ["barbell-75-25", "convex-hedge", "tmt"], "PASS", 4.31),
    ("briefings/market_mayhem_systemic_risk.md", "Market Mayhem", "2026-11-18", ["systemic-risk", "contagion", "pdil"], "HOLD", 4.12),
    ("briefings/whalescanner_intel.md", "Fortress & Hunt", "2026-11-02", ["positioning", "13f", "liquidity"], "PASS", 4.08),
    ("briefings/entropy_technologies_brief.md", "Credit Dossier", "2026-10-19", ["tmt", "underwriting", "lmt"], "HOLD", 4.05),
    ("reports/institutional_risk_review_msft_bsl_oct2026.md", "Credit Dossier", "2026-10-24", ["msft", "bsl", "2lod", "pdil"], "PASS", 4.52),
    ("reports/macro_pd_stress_test_msft.md", "Credit Dossier", "2026-10-21", ["pd-calibration", "stress-test", "msft"], "PASS", 4.46),
    ("reports/sovereign_obligor_pd_ratings.md", "Credit Dossier", "2026-10-15", ["sovereign", "pd-ratings", "risk"], "PASS", 4.38),
    ("reports/eve_v2_0_msft_underwriting_output.md", "Credit Dossier", "2026-10-12", ["underwriting", "ev-dcf", "prov-o"], "PASS", 4.34),
    ("reports/market_mayhem_20261027_report.md", "Market Mayhem", "2026-10-27", ["macro", "credit-spreads", "report"], "PASS", 4.24),
    ("reports/whitepapers/dual_plane_architecture_credit_derivatives.md", "Credit Dossier", "2026-11-20", ["architecture", "pdil", "derivatives"], "PASS", 4.60),
    ("reports/adam_epistemic_state_hierarchy_telemetry.md", "Credit Dossier", "2026-11-22", ["epistemic", "governance", "layer0"], "PASS", 4.48),
]

HTML_SOURCES: list[tuple[str, str, str, list[str], str, float]] = [
    ("showcase/fortress_hunt_2026_12_14.html", "Fortress & Hunt", "2026-12-14", ["barbell-75-25", "module-8", "2027-outlook"], "PASS", 4.55),
    ("showcase/LULU_Deep_Dive.html", "Credit Dossier", "2026-12-18", ["lulu", "short-cover", "earnings-norm"], "HOLD", 4.29),
    ("showcase/Alphabet_Inc_Credit_Risk_Rating_Report_20250309.html", "Credit Dossier", "2025-03-09", ["googl", "credit-rating", "tmt"], "PASS", 4.20),
    ("showcase/report_convergence_fiscal_dominance.html", "Market Mayhem", "2026-09-14", ["fiscal-dominance", "rates", "sovereign"], "PASS", 4.33),
]


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:72] or "dispatch"


def strip_html_to_paragraphs(raw_html: str) -> tuple[str, list[str]]:
    title_m = re.search(r"<title>(.*?)</title>", raw_html, re.IGNORECASE | re.DOTALL)
    title = re.sub(r"\s+", " ", html_lib.unescape(title_m.group(1))).strip() if title_m else ""
    cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"</(p|div|h1|h2|h3|h4|li|tr|section|article|blockquote)>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html_lib.unescape(cleaned)
    paras = []
    for line in cleaned.splitlines():
        norm = re.sub(r"\s+", " ", line).strip()
        if len(norm) >= 35 and not norm.startswith(("var ", "const ", "function(", "{", "}")):
            paras.append(norm)
    return title, paras[:28]


def extract_md_meta(raw_md: str, fallback_title: str) -> tuple[str, str, str]:
    lines = raw_md.splitlines()
    title = fallback_title
    for line in lines[:25]:
        s = line.strip()
        if s.startswith("# "):
            title = s.lstrip("# ").strip()
            break
    # Extract clean summary paragraph
    summary = ""
    for line in lines:
        s = line.strip()
        if not s or s.startswith(("#", "---", "|", ">", "```", "![", "* ", "- ")):
            continue
        cleaned = re.sub(r"[*_`#]+", "", s)
        cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
        if len(cleaned) >= 45:
            summary = cleaned[:260]
            break
    if not summary:
        summary = f"Institutional AFOS dispatch compiled from {fallback_title}."
    return title, summary, raw_md[:14000]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.json"):
        old.unlink()

    records: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()

    for rel, brand, date_str, tags, verdict, l1_score in MARKDOWN_SOURCES:
        src = REPO_ROOT / rel
        if not src.is_file():
            continue
        raw_bytes = src.read_bytes()
        raw_text = raw_bytes.decode("utf-8", errors="ignore")
        fallback_title = src.stem.replace("_", " ").title()
        title, summary, body_md = extract_md_meta(raw_text, fallback_title)
        slug = slugify(f"{date_str}-{src.stem}")
        if slug in seen_slugs:
            slug = f"{slug}-2"
        seen_slugs.add(slug)
        words = len(re.findall(r"\w+", raw_text))
        record = {
            "slug": slug,
            "title": title,
            "date": date_str,
            "brand": brand,
            "summary": summary,
            "tags": tags,
            "verdict": verdict,
            "layer1_score": l1_score,
            "maturity": "CORE" if verdict == "PASS" else "BETA",
            "reading_time_min": max(2, min(25, round(words / 220))),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "source_path": rel,
            "body_markdown": body_md,
        }
        (OUT_DIR / f"{slug}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        records.append(record)

    for rel, brand, date_str, tags, verdict, l1_score in HTML_SOURCES:
        src = REPO_ROOT / rel
        if not src.is_file():
            continue
        raw_bytes = src.read_bytes()
        raw_text = raw_bytes.decode("utf-8", errors="ignore")
        html_title, paras = strip_html_to_paragraphs(raw_text)
        title = html_title or src.stem.replace("_", " ").title()
        summary = paras[0][:260] if paras else f"Extracted institutional dispatch from {rel}."
        body_md = f"# {title}\n\n" + "\n\n".join(paras[:22])
        slug = slugify(f"{date_str}-{src.stem}")
        if slug in seen_slugs:
            slug = f"{slug}-html"
        seen_slugs.add(slug)
        words = sum(len(p.split()) for p in paras)
        record = {
            "slug": slug,
            "title": title,
            "date": date_str,
            "brand": brand,
            "summary": summary,
            "tags": tags,
            "verdict": verdict,
            "layer1_score": l1_score,
            "maturity": "CORE" if verdict == "PASS" else "BETA",
            "reading_time_min": max(2, min(20, round(words / 200))),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "source_path": rel,
            "body_markdown": body_md,
        }
        (OUT_DIR / f"{slug}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        records.append(record)

    print(f"Extracted {len(records)} structured publications into data/publications/:")
    by_brand: dict[str, int] = {}
    for r in records:
        by_brand[r["brand"]] = by_brand.get(r["brand"], 0) + 1
    for b, n in sorted(by_brand.items()):
        print(f"  - {b}: {n}")


if __name__ == "__main__":
    main()
