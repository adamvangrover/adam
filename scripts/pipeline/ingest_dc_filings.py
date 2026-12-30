#!/usr/bin/env python3
"""Stage 1C Data Center, Hyperscaler Lease & MW Power Capacity Extractor (SEC EDGAR Live).

    python3 scripts/pipeline/ingest_dc_filings.py [--tickers MSFT,AMZN,EQIX,CEG]

Extracts two verified institutional datasets for every Tech/AI Infrastructure, Data Center REIT,
and Power/Grid issuer in config/coverage_universe.yaml:
  1. Standardized US-GAAP ASC 842 Lease Liabilities & Undiscounted Commitments from SEC EDGAR
     CompanyFacts XBRL (OperatingLeaseLiability, FinanceLeaseLiability,
     LesseeOperatingLeaseLiabilityPaymentsDue, LesseeFinanceLeaseLiabilityPaymentsDue,
     OperatingLeaseRightOfUseAsset, OperatingLeaseCost, PaymentsToAcquirePropertyPlantAndEquipment).
  2. Verbatim 10-K / 10-Q narrative disclosures for:
     - Off-balance-sheet / not-yet-commenced data center & AI compute lease commitments ($B)
     - Disclosed MW / GW critical-load or power-generation capacity (MW)

Zero fabricated numbers: every value carries an explicit epistemic tag
(OBSERVED_XBRL, OBSERVED_10K_EXCERPT, or UNDISCLOSED) plus filing accession & SHA-256 hash.
Output: data/intel/datacenter_filings_latest.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIVERSE_CFG = REPO_ROOT / "config" / "coverage_universe.yaml"
OUT_PATH = REPO_ROOT / "data" / "intel" / "datacenter_filings_latest.json"

SEC_HEADERS = {
    "User-Agent": "ADAM-OS-Institutional-Research/30.3 (contact: research@adam-os.org)",
    "Accept-Encoding": "gzip",
}

LEASE_INSTANT_TAGS: dict[str, tuple[str, ...]] = {
    "operating_lease_liability": ("OperatingLeaseLiability",),
    "operating_lease_current": ("OperatingLeaseLiabilityCurrent",),
    "operating_lease_noncurrent": ("OperatingLeaseLiabilityNoncurrent",),
    "finance_lease_liability": ("FinanceLeaseLiability",),
    "finance_lease_current": ("FinanceLeaseLiabilityCurrent",),
    "finance_lease_noncurrent": ("FinanceLeaseLiabilityNoncurrent",),
    "operating_lease_payments_due": (
        "LesseeOperatingLeaseLiabilityPaymentsDue",
        "OperatingLeasesFutureMinimumPaymentsDue",
    ),
    "finance_lease_payments_due": (
        "FinanceLeaseLiabilityPaymentsDue",
        "CapitalLeasesFutureMinimumPaymentsDue",
    ),
    "operating_lease_rou_asset": ("OperatingLeaseRightOfUseAsset",),
}

LEASE_DURATION_TAGS: dict[str, tuple[str, ...]] = {
    "operating_lease_cost": ("OperatingLeaseCost", "LeaseCost"),
    "capex_observed": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ),
}

# Regex patterns for verbatim 10-K/10-Q extraction (strictly grounded to filing prose)
UNCOMMENCED_RE = re.compile(
    r"(?:additional\s+(?:operating|finance|operating\s+and\s+finance)?\s*leases?"
    r"|leases?(?:,\s*primarily\s+for\s+data\s*centers?,?)?\s+that\s+(?:have|had)\s+not\s+yet\s+commenced"
    r"|not\s+yet\s+commenced(?:\s+operating|\s+finance)?\s+leases?"
    r"|uncommenced\s+(?:operating|finance)?\s*leases?"
    r"|finance\s+leases,?\s+primarily\s+for\s+data\s*centers?,?\s+that\s+(?:have|had)\s+not\s+yet\s+commenced)"
    r"[^.]{0,240}?\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(billion|million)\b",
    re.IGNORECASE,
)
UNCOMMENCED_REV_RE = re.compile(
    r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(billion|million)\b[^.]{0,180}?"
    r"(?:leases?[^.]{0,90}?not\s+yet\s+commenced|not\s+yet\s+commenced[^.]{0,90}?leases?"
    r"|unconditional\s+purchase\s+commitments\s+for\s+cloud\s+infrastructure[^.]{0,80}?commence)",
    re.IGNORECASE,
)
# Tabular ASC 842 contractual commitments line (e.g. AMZN 10-K "Leases not yet commenced ... 96,373" in $M)
UNCOMMENCED_TABLE_RE = re.compile(
    r"Leases\s+not\s+yet\s+commenced\s+(?:[0-9,]+\s+){4,6}([0-9][0-9,]{3,})\b",
    re.IGNORECASE,
)
POWER_CAP_RE = re.compile(
    r"(?:owns?\s+(?:approximately|about|over|nearly)?|operates?\s+(?:approximately|about|over)?|"
    r"had\s+(?:approximately|about|over)?|generating\s+capacity\s+of\s+(?:approximately|about|over)?|"
    r"generation\s+capacity\s+of\s+(?:approximately|about|over)?|"
    r"total\s+(?:potential\s+|generating\s+|generation\s+|net\s+)?capacity\s+(?:of|was)\s+(?:approximately|about|over)?|"
    r"accommodate\s+(?:over|approximately|more\s+than)\s+|"
    r"support\s+(?:approximately|over)\s+|total\s+portfolio\s+to\s+|"
    r"approximately\s+|totaling\s+(?:approximately\s+)?)"
    r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(gigawatts?|GW|megawatts?|MW)\b",
    re.IGNORECASE,
)
ISO_EXCLUDE_RE = re.compile(r"\b(?:ercot|pjm|miso|caiso|nyiso|iso-ne|peak\s+demand|system\s+peak|rto)\b", re.IGNORECASE)
DC_POWER_CONTEXT_WORDS = (
    "data center",
    "generation",
    "generating",
    "nuclear",
    "electric",
    "power",
    "megawatt",
    "gigawatt",
    "critical",
    "cabinet",
    "colocation",
    "fleet",
    "utility",
    "solar",
    "wind",
    "gas",
    "storage",
)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sec_get(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers=SEC_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310 - official sec.gov API
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
            return gzip.decompress(raw)
        return raw


def _latest_xbrl_usd(
    us_gaap: dict[str, Any],
    tags: tuple[str, ...],
    *,
    duration: bool = False,
) -> tuple[float | None, str | None, str | None, str | None]:
    """Return (usd_millions, tag_used, period_end, form) for the latest 10-K/10-Q fact."""
    best: tuple[str, str, float, str, str] | None = None  # (end, filed, val, tag, form)
    for tag in tags:
        node = us_gaap.get(tag)
        if not node:
            continue
        usd_list = (node.get("units") or {}).get("USD") or []
        for item in usd_list:
            form = str(item.get("form") or "")
            if form not in ("10-K", "10-Q", "20-F"):
                continue
            val = item.get("val")
            end = str(item.get("end") or "")
            filed = str(item.get("filed") or "")
            if val is None or not end:
                continue
            if duration:
                start = str(item.get("start") or "")
                if not start:
                    continue
                try:
                    days = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).days
                except ValueError:
                    continue
                if form == "10-K" and not (300 <= days <= 400):
                    continue
                if form == "10-Q":
                    continue
            cand = (end, filed, float(val) / 1e6, tag, form)
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand
        if best is not None:
            break
    if best is None:
        return None, None, None, None
    return round(best[2], 1), best[3], best[0], best[4]


def _clean_html_text(raw_html: str) -> str:
    txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    return re.sub(r"\s+", " ", txt)


def _to_billions(num_str: str, unit: str) -> float:
    val = float(num_str.replace(",", ""))
    u = unit.lower()
    if u.startswith("m"):
        return round(val / 1000.0, 2)
    return round(val, 2)


def _extract_uncommenced_leases(clean_text: str) -> tuple[float | None, str | None]:
    hits: list[tuple[float, str]] = []
    for pat in (UNCOMMENCED_RE, UNCOMMENCED_REV_RE):
        for m in pat.finditer(clean_text):
            amt_b = _to_billions(m.group(1), m.group(2))
            if 0.05 <= amt_b <= 500.0:
                s = max(0, m.start() - 60)
                e = min(len(clean_text), m.end() + 90)
                hits.append((amt_b, clean_text[s:e].strip()))
    for m in UNCOMMENCED_TABLE_RE.finditer(clean_text):
        amt_b = round(float(m.group(1).replace(",", "")) / 1000.0, 2)
        if 0.05 <= amt_b <= 500.0:
            s = max(0, m.start() - 40)
            e = min(len(clean_text), m.end() + 60)
            hits.append((amt_b, clean_text[s:e].strip()))
    if not hits:
        return None, None
    hits.sort(key=lambda x: x[0], reverse=True)
    return hits[0][0], hits[0][1][:260]


def _extract_mw_capacity(clean_text: str, *, is_power_or_reit: bool) -> tuple[float | None, str | None]:
    if not is_power_or_reit:
        return None, None
    hits: list[tuple[float, str]] = []
    for m in POWER_CAP_RE.finditer(clean_text):
        num = float(m.group(1).replace(",", ""))
        unit = m.group(2).lower()
        mw = num * 1000.0 if unit.startswith("g") else num
        if not (100.0 <= mw <= 120000.0):
            continue
        s = max(0, m.start() - 100)
        e = min(len(clean_text), m.end() + 120)
        ctx = clean_text[s:e].strip()
        if ISO_EXCLUDE_RE.search(ctx):
            continue
        low = ctx.lower()
        if any(w in low for w in DC_POWER_CONTEXT_WORDS):
            hits.append((round(mw, 1), ctx[:260]))
    if not hits:
        return None, None
    hits.sort(key=lambda x: x[0], reverse=True)
    return hits[0][0], hits[0][1]


def _fetch_latest_10k_text(cik: str) -> tuple[str | None, dict[str, str]]:
    """Fetch latest 10-K (or 10-Q) primary HTML text from SEC EDGAR submissions API."""
    sub_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    raw = _sec_get(sub_url, timeout=20)
    sub = json.loads(raw.decode("utf-8", errors="replace"))
    recent = (sub.get("filings") or {}).get("recent") or {}
    forms = recent.get("form") or []
    accs = recent.get("accessionNumber") or []
    docs = recent.get("primaryDocument") or []
    dates = recent.get("filingDate") or []
    for target_form in ("10-K", "10-Q"):
        for idx, frm in enumerate(forms):
            if frm == target_form and idx < len(accs) and idx < len(docs):
                acc = accs[idx]
                doc = docs[idx]
                fdate = dates[idx] if idx < len(dates) else ""
                acc_nodash = acc.replace("-", "")
                doc_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}/{doc}"
                try:
                    raw_doc = _sec_get(doc_url, timeout=30)
                except Exception:
                    continue
                meta = {
                    "form": frm,
                    "accession": acc,
                    "filing_date": fdate,
                    "source_uri": doc_url,
                    "source_sha256": _sha256(raw_doc),
                }
                # Clean full HTML filing (up to 15 MB) so deep Lease Notes are never truncated
                text = raw_doc.decode("utf-8", errors="ignore")[:15_000_000]
                return _clean_html_text(text), meta
    return None, {}


def ingest_issuer(issuer: dict[str, Any]) -> dict[str, Any]:
    tkr = issuer["ticker"]
    cik = issuer["cik"]
    sector = issuer.get("sector", "")
    tech_seg = issuer.get("tech_segment") or ""
    is_dc = bool(issuer.get("is_data_center_ai"))
    is_power_or_reit = (
        sector in ("Utilities", "Real Estate")
        or tech_seg in ("Data Center REITs & Colocation", "AI Power, Grid & Cooling", "Hyperscalers & Cloud")
    )

    cf_url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    cf_raw = _sec_get(cf_url, timeout=25)
    cf_sha = _sha256(cf_raw)
    cf = json.loads(cf_raw.decode("utf-8", errors="replace"))
    us_gaap = (cf.get("facts") or {}).get("us-gaap") or {}

    xbrl_vals: dict[str, float | None] = {}
    tags_used: dict[str, str] = {}
    period_end = ""
    for field, tags in LEASE_INSTANT_TAGS.items():
        val, tag, pend, _ = _latest_xbrl_usd(us_gaap, tags, duration=False)
        xbrl_vals[field] = val
        if tag:
            tags_used[field] = tag
        if pend and pend > period_end:
            period_end = pend
    for field, tags in LEASE_DURATION_TAGS.items():
        val, tag, pend, _ = _latest_xbrl_usd(us_gaap, tags, duration=True)
        xbrl_vals[field] = val
        if tag:
            tags_used[field] = tag
        if pend and pend > period_end:
            period_end = pend

    op_liab = xbrl_vals.get("operating_lease_liability")
    if op_liab is None and (xbrl_vals.get("operating_lease_current") is not None or xbrl_vals.get("operating_lease_noncurrent") is not None):
        op_liab = round((xbrl_vals.get("operating_lease_current") or 0.0) + (xbrl_vals.get("operating_lease_noncurrent") or 0.0), 1)
    fin_liab = xbrl_vals.get("finance_lease_liability")
    if fin_liab is None and (xbrl_vals.get("finance_lease_current") is not None or xbrl_vals.get("finance_lease_noncurrent") is not None):
        fin_liab = round((xbrl_vals.get("finance_lease_current") or 0.0) + (xbrl_vals.get("finance_lease_noncurrent") or 0.0), 1)

    total_on_bs_leases_m = round((op_liab or 0.0) + (fin_liab or 0.0), 1) if (op_liab is not None or fin_liab is not None) else None
    total_undiscounted_m = (
        round((xbrl_vals.get("operating_lease_payments_due") or 0.0) + (xbrl_vals.get("finance_lease_payments_due") or 0.0), 1)
        if (xbrl_vals.get("operating_lease_payments_due") is not None or xbrl_vals.get("finance_lease_payments_due") is not None)
        else None
    )

    # Fetch latest 10-K/10-Q prose for uncommenced data center lease commitments & MW capacity
    uncommenced_b: float | None = None
    uncommenced_excerpt: str | None = None
    mw_capacity: float | None = None
    mw_excerpt: str | None = None
    filing_meta: dict[str, str] = {}
    if is_dc or is_power_or_reit:
        try:
            time.sleep(0.15)
            clean_txt, filing_meta = _fetch_latest_10k_text(cik)
            if clean_txt:
                uncommenced_b, uncommenced_excerpt = _extract_uncommenced_leases(clean_txt)
                mw_capacity, mw_excerpt = _extract_mw_capacity(clean_txt, is_power_or_reit=is_power_or_reit)
        except Exception:
            pass

    return {
        "ticker": tkr,
        "entity_name": issuer["name"],
        "cik": cik,
        "sector": sector,
        "tech_segment": tech_seg,
        "is_data_center_ai": is_dc,
        "xbrl_period_end": period_end,
        "epistemic_leases": "OBSERVED_XBRL" if total_on_bs_leases_m is not None else "UNDISCLOSED",
        "operating_lease_liability_m": op_liab,
        "finance_lease_liability_m": fin_liab,
        "total_on_bs_lease_liability_m": total_on_bs_leases_m,
        "total_undiscounted_lease_commitments_m": total_undiscounted_m,
        "operating_lease_rou_asset_m": xbrl_vals.get("operating_lease_rou_asset"),
        "annual_lease_cost_m": xbrl_vals.get("operating_lease_cost"),
        "annual_capex_observed_m": xbrl_vals.get("capex_observed"),
        "uncommenced_lease_commitments_usd_b": uncommenced_b,
        "uncommenced_epistemic": "OBSERVED_10K_EXCERPT" if uncommenced_b is not None else "UNDISCLOSED",
        "uncommenced_excerpt": uncommenced_excerpt,
        "disclosed_power_capacity_mw": mw_capacity,
        "power_capacity_epistemic": "OBSERVED_10K_EXCERPT" if mw_capacity is not None else "UNDISCLOSED",
        "power_capacity_excerpt": mw_excerpt,
        "xbrl_tags_used": tags_used,
        "xbrl_source_uri": cf_url,
        "xbrl_source_sha256": cf_sha,
        "filing_10k": filing_meta,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default="", help="Optional comma-separated ticker subset")
    args = ap.parse_args()

    cfg = yaml.safe_load(UNIVERSE_CFG.read_text(encoding="utf-8"))
    subset = {t.strip().upper() for t in args.tickers.split(",") if t.strip()} if args.tickers else set()
    targets = [
        i for i in cfg["issuers"]
        if (i.get("is_data_center_ai") or i.get("tech_segment") or i.get("sector") in ("Information Technology", "Utilities", "Real Estate"))
        and (not subset or i["ticker"] in subset)
    ]

    existing = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.is_file() else {}
    records: dict[str, Any] = dict(existing.get("issuers", {})) if subset else {}

    lease_obs = 0
    uncomm_obs = 0
    mw_obs = 0
    for idx, iss in enumerate(targets, 1):
        tkr = iss["ticker"]
        try:
            rec = ingest_issuer(iss)
            records[tkr] = rec
            if rec["total_on_bs_lease_liability_m"] is not None:
                lease_obs += 1
            if rec["uncommenced_lease_commitments_usd_b"] is not None:
                uncomm_obs += 1
            if rec["disclosed_power_capacity_mw"] is not None:
                mw_obs += 1
        except Exception as exc:
            print(f"[WARN] {tkr}: {exc}", file=sys.stderr)
        if idx % 10 == 0:
            print(f"  processed {idx}/{len(targets)} DC/Tech/Power issuers...", flush=True)
        time.sleep(0.14)

    payload = {
        "schema_version": "1.0.0",
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issuer_count": len(records),
        "xbrl_leases_observed": sum(1 for r in records.values() if r.get("total_on_bs_lease_liability_m") is not None),
        "uncommenced_leases_observed": sum(1 for r in records.values() if r.get("uncommenced_lease_commitments_usd_b") is not None),
        "power_capacity_mw_observed": sum(1 for r in records.values() if r.get("disclosed_power_capacity_mw") is not None),
        "issuers": dict(sorted(records.items())),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Stage 1C DC Filings Complete: issuers={payload['issuer_count']} | "
        f"XBRL leases={payload['xbrl_leases_observed']} | "
        f"uncommenced 10-K leases={payload['uncommenced_leases_observed']} | "
        f"10-K MW capacity={payload['power_capacity_mw_observed']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
