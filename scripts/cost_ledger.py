#!/usr/bin/env python3
"""Track model and cloud prices, log usage, and score cost estimates (docs/COST_LEDGER.md).

    python scripts/cost_ledger.py refresh                       # append today's public prices
    python scripts/cost_ledger.py estimate --id run-7 --workload "Stage A" --model gpt-6.3-astra --calls 40 --input 6000 --output 900
    python scripts/cost_ledger.py estimate --id gpu-1 --workload "vLLM test" --vm Standard_NC24ads_A100_v4 --hours 6
    python scripts/cost_ledger.py actual --id inv-7 --estimate run-7 --usd 3.91 --reference "OpenAI invoice 2026-12"
    python scripts/cost_ledger.py import-run evals/runs/<batch>/runs.jsonl --estimate run-7
    python scripts/cost_ledger.py report --write
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.adam.core import costs  # noqa: E402

LEDGER = ROOT / "state" / "cost_ledger.jsonl"
CONFIG = ROOT / "config" / "cost_sources.yaml"
REGISTRY = ROOT / "evals" / "model_registry.yaml"
REPORT = ROOT / "docs" / "COST_REPORT.md"
OPENROUTER = "https://openrouter.ai/api/v1/models"
AZURE = "https://prices.azure.com/api/retail/prices"
REGISTRY_FIELDS = {"input": "usd_per_1m_in", "cached_input": "usd_per_1m_cached_in", "output": "usd_per_1m_out"}
OPENROUTER_FIELDS = {"input": "prompt", "cached_input": "input_cache_read", "output": "completion"}
SHORT = {"input": "in", "cached_input": "cached in", "output": "out"}


def _get(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "adam-cost-ledger"})
    with urllib.request.urlopen(request, timeout=60) as resp:  # nosec B310 - https only, fixed hosts
        return json.load(resp)


def token_prices(item: str, values: dict[str, float], **common: Any) -> list[costs.Price]:
    return [costs.Price(item=item, unit=costs.TOKEN_UNITS[kind], usd=usd, **common) for kind, usd in values.items()]


def registry_prices(at: datetime, path: Path = REGISTRY, source: str = "model_registry") -> list[costs.Price]:
    rows = []
    for entry in yaml.safe_load(path.read_text(encoding="utf-8"))["providers"]:
        if entry.get("endpoint_env"):  # self-hosted: priced by GPU hour
            continue
        rows += token_prices(entry["alias"], {kind: entry[field] for kind, field in REGISTRY_FIELDS.items()}, at=at,
                             label="supplied", source=source, reference=path.relative_to(ROOT).as_posix())
    return rows


def openrouter_prices(at: datetime, config: dict[str, Any], doc: dict[str, Any]) -> list[costs.Price]:
    listed = {model["id"]: model["pricing"] for model in doc["data"]}
    rows = []
    for alias, slug in config["openrouter"].items():
        if slug not in listed:
            print(f"warning: {slug} is not listed on OpenRouter", file=sys.stderr)
            continue
        values = {kind: round(float(listed[slug][field]) * 1e6, 6) for kind, field in OPENROUTER_FIELDS.items() if field in listed[slug]}
        rows += token_prices(alias, values, at=at, label="observed", source="openrouter", reference=f"https://openrouter.ai/{slug}")
    return rows


def azure_prices(at: datetime, region: str, sku: str, doc: dict[str, Any]) -> list[costs.Price]:
    rows = [item for item in doc["Items"] if item["type"] == "Consumption" and item["unitOfMeasure"] == "1 Hour"
            and "Windows" not in item["productName"] and not any(w in item["skuName"] for w in ("Spot", "Low Priority"))]
    if len(rows) != 1:
        print(f"warning: {sku} has {len(rows)} on-demand Linux prices in {region}; skipped", file=sys.stderr)
        return []
    return [costs.Price(at=at, item=sku, unit="usd_per_hour", usd=rows[0]["retailPrice"], label="observed", source="azure_retail",
                        reference=f"{AZURE}?$filter=armRegionName eq '{region}' and armSkuName eq '{sku}'")]


def refresh(ledger: costs.CostLedger, config: dict[str, Any]) -> int:
    at, rows, failed = costs.utc_now(), [], []
    rows += registry_prices(at)
    try:
        rows += openrouter_prices(at, config, _get(OPENROUTER))
    except (OSError, KeyError, ValueError) as exc:
        failed.append(f"openrouter: {exc}")
    region = config["azure"]["region"]
    for sku in config["azure"]["skus"]:
        query = urllib.parse.urlencode({"$filter": f"armRegionName eq '{region}' and armSkuName eq '{sku}'"})
        try:
            rows += azure_prices(at, region, sku, _get(f"{AZURE}?{query}"))
        except (OSError, KeyError, ValueError) as exc:
            failed.append(f"azure {sku}: {exc}")
    print(f"added {len(ledger.append(rows))} price rows")
    for failure in failed:
        print(f"not refreshed: {failure}", file=sys.stderr)
    return 2 if failed else 0


def import_pack(ledger: costs.CostLedger, path: Path) -> int:
    """Record prices from a pasted portable pack, whose providers are a mapping under a 'providers:' key."""
    text = html.unescape(path.read_text(encoding="utf-8"))
    block = text[text.index("\nproviders:\n"):]
    lines = block.lstrip("\n").splitlines()
    end = next((i for i, line in enumerate(lines[1:], 1) if line and (line.lstrip().startswith("<") or not line.startswith((" ", "#")))), len(lines))
    rows = []
    for alias, entry in yaml.safe_load("\n".join(lines[:end]))["providers"].items():
        if "vpc" in alias:
            continue
        rows += token_prices(alias, {kind: entry[field] for kind, field in REGISTRY_FIELDS.items() if entry.get(field) is not None},
                             at=costs.utc_now(), label="supplied", source="user_pack", reference=path.name)
    print(f"added {len(ledger.append(rows))} price rows")
    return 0


def estimate(ledger: costs.CostLedger, config: dict[str, Any], args: argparse.Namespace) -> int:
    at, records = costs.utc_now(), ledger.records()
    if args.model:
        category = "inference"
        lines = [line.model_copy(update={"quantity": line.quantity * args.calls})
                 for line in costs.token_lines(args.model, args.input, args.cached, args.output)]
        limits = {p["alias"]: p.get("long_context_threshold_tokens") for p in yaml.safe_load(REGISTRY.read_text())["providers"]}
        if args.input > (limits.get(args.model) or float("inf")):
            print(f"warning: {args.input} input tokens is past the long-context threshold; the real rate may be higher", file=sys.stderr)
    elif args.item:
        if not args.unit:
            raise costs.CostLedgerError("--item needs --unit and --quantity")
        category, lines = "cloud", [costs.Line(item=args.item, unit=args.unit, quantity=args.quantity)]
    else:
        category, lines = "compute", [costs.Line(item=args.vm, unit="usd_per_hour", quantity=args.hours)]
    factor = costs.score(records, category, config["min_scored_for_calibration"])["calibration_factor"]
    if not sum(line.quantity for line in lines):
        raise costs.CostLedgerError("the estimated quantity must be above zero")
    row = costs.Estimate(at=at, estimate_id=args.id, category=category, workload=args.workload, calibration_factor=factor,
                         lines=costs.price_lines(lines, records, config["source_priority"], at))
    ledger.append([row])
    low, high = sum(x.usd_low for x in row.lines), sum(x.usd_high for x in row.lines)
    print(f"{row.estimate_id}: ${row.usd:,.4f} [MODEL EST.], ${low:,.4f} to ${high:,.4f} across price sources, "
          f"calibration x{factor:.3f}")
    return 0


def actual(ledger: costs.CostLedger, args: argparse.Namespace) -> int:
    linked = next((r for r in ledger.records() if isinstance(r, costs.Estimate) and r.estimate_id == args.estimate), None)
    if args.estimate and linked is None:
        raise costs.CostLedgerError(f"no such estimate: {args.estimate}")
    category = linked.category if linked else args.category
    added = ledger.append([costs.Actual(at=costs.utc_now(), actual_id=args.id, estimate_id=args.estimate, category=category,
                                        usd=args.usd, label="observed", reference=args.reference)])
    print("recorded" if added else f"already recorded: {args.id}")
    return 0


def import_run(ledger: costs.CostLedger, config: dict[str, Any], args: argparse.Namespace) -> int:
    """One benchmark batch becomes one metered actual: provider token counts at current prices."""
    totals: dict[tuple[str, str], float] = defaultdict(float)
    batches, skipped, kept = set(), 0, 0
    for raw in filter(str.strip, args.runs.read_text(encoding="utf-8").splitlines()):
        run = json.loads(raw)
        if run["dry_run"] or run["usage_source"] != "provider":
            skipped += 1
            continue
        kept += 1
        batches.add(run["batch_id"])
        parts = costs.token_lines(run["model_alias"], run["input_tokens"], run["cached_input_tokens"], run["output_tokens"])
        if run["verifier_input_tokens"] or run["verifier_output_tokens"]:
            parts += costs.token_lines(run["verifier_alias"], run["verifier_input_tokens"],
                                       run.get("verifier_cached_input_tokens", 0), run["verifier_output_tokens"])
        for line in parts:
            totals[line.item, line.unit] += line.quantity
    if skipped:
        print(f"skipped {skipped} runs without provider token counts", file=sys.stderr)
    if len(batches) != 1:
        raise costs.CostLedgerError(f"expected runs from one batch, found {len(batches)}")
    at, records = costs.utc_now(), ledger.records()
    lines = [costs.Line(item=item, unit=unit, quantity=quantity) for (item, unit), quantity in sorted(totals.items())]
    usd = sum(x.usd for x in costs.price_lines(lines, records, config["source_priority"], at))
    if args.estimate and (skipped or not (args.runs.parent / "summary.json").is_file()):  # written when a batch finishes
        raise costs.CostLedgerError("the batch is incomplete, so it cannot score an estimate")
    added = ledger.append([costs.Actual(at=at, actual_id=f"run:{batches.pop()}", estimate_id=args.estimate, category="inference",
                                        lines=lines, usd=usd, label="metered", reference=args.runs.name)])
    print(f"{'recorded' if added else 'already recorded'}: {kept} runs, ${usd:,.4f} at list price")
    return 0


def _cell(price: costs.Price | None) -> str:
    return "–" if price is None else f"${price.usd:g}"


def render(records: list[Any], config: dict[str, Any]) -> str:
    out = ["# Cost report", "", "Generated by `scripts/cost_ledger.py report --write` from `state/cost_ledger.jsonl`. Do not edit.", ""]
    if not records:
        return "\n".join([*out, "No records yet.", ""])
    as_of, book, priority = max(r.at for r in records), costs.current_prices(records), config["source_priority"]
    out += [f"Latest record: {as_of:%Y-%m-%d}.", "", "## Model prices", "",
            "USD per 1M input / cached input / output tokens. **Used** is the price estimates use.", ""]
    models = sorted({item for item, unit in book if unit in costs.TOKEN_UNITS.values()})
    out += ["| Model | Used | Label | Source | As of | Other sources that disagree |", "|---|---|---|---|---|---|"]
    for item in models:
        table = {kind: book.get((item, unit), {}) for kind, unit in costs.TOKEN_UNITS.items()}
        best = {kind: costs.preferred(row, priority) if row else None for kind, row in table.items()}
        lead = best["input"] or best["output"]
        others = []
        for source in sorted({s for row in table.values() for s in row}):
            diffs = [f"{SHORT[kind]} {_cell(row[source])}" for kind, row in table.items()
                     if source in row and row[source].usd != best[kind].usd]
            if diffs:
                others.append(f"{source}: {', '.join(diffs)}")
        stale = " (stale)" if (as_of - lead.at).days > config["stale_after_days"] else ""
        out.append(f"| {item} | {' / '.join(_cell(best[kind]) for kind in table)} | {lead.label} | {lead.source} | "
                   f"{lead.at:%Y-%m-%d}{stale} | {'; '.join(others) or 'none'} |")
    machines = sorted(key for key in book if key[1] not in costs.TOKEN_UNITS.values())
    if machines:
        out += ["", "## Cloud prices", "", "| Item | Unit | USD | Label | Source | As of |", "|---|---|---|---|---|---|"]
        for key in machines:
            price = costs.preferred(book[key], priority)
            out.append(f"| {key[0]} | {key[1].removeprefix('usd_per_')} | {price.usd:g} | {price.label} | {price.source} | {price.at:%Y-%m-%d} |")
    out += ["", "## Estimate accuracy", ""]
    minimum = config["min_scored_for_calibration"]
    scores = [s for s in (costs.score(records, c, minimum) for c in ("inference", "compute", "cloud")) if s["scored"]]
    if not scores:
        out.append("No estimate has been matched with an actual cost yet.")
    else:
        out += ["| Category | Scored | Billed | Mean error | Bias | Inside range | Calibration |", "|---|---|---|---|---|---|---|"]
        out += [f"| {s['category']} | {s['scored']} | {s['billed']} | {s['mean_abs_error_pct']:.1%} | {s['bias_pct']:+.1%} | "
                f"{s['within_range']} of {s['scored']} | x{s['calibration_factor']:.3f} |" for s in scores]
    actuals = [r for r in records if isinstance(r, costs.Actual)]
    if actuals:
        estimates = {r.estimate_id: r for r in records if isinstance(r, costs.Estimate)}
        out += ["", "## Usage and actual cost", "", "| Date | ID | Category | Actual | Label | Estimate | Miss from usage | Miss from price |",
                "|---|---|---|---|---|---|---|---|"]
        for row in actuals:
            linked = estimates.get(row.estimate_id)
            split = costs.variance(linked, row) if linked else {"usage_usd": None, "price_usd": None}
            cells = ["–" if value is None else f"${value:+,.2f}" for value in (split["usage_usd"], split["price_usd"])]
            out.append(f"| {row.at:%Y-%m-%d} | {row.actual_id} | {row.category} | ${row.usd:,.2f} | {row.label} | "
                       f"{f'${linked.usd:,.2f}' if linked else '–'} | {cells[0]} | {cells[1]} |")
    return "\n".join([*out, ""])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("refresh", help="append current public prices")
    pack = sub.add_parser("import-pack", help="append prices from a pasted portable pack")
    pack.add_argument("path", type=Path)
    price = sub.add_parser("price", help="append one price you looked up")
    for name in ("--item", "--unit", "--source", "--reference"):
        price.add_argument(name, required=True)
    price.add_argument("--usd", type=float, required=True)
    price.add_argument("--label", choices=["observed", "supplied", "estimated"], required=True)
    est = sub.add_parser("estimate", help="record an estimate before a run")
    est.add_argument("--id", required=True)
    est.add_argument("--workload", required=True)
    what = est.add_mutually_exclusive_group(required=True)
    what.add_argument("--model")
    what.add_argument("--vm", help="priced machine, with --hours")
    what.add_argument("--item", help="any other priced item, with --unit and --quantity")
    est.add_argument("--unit")
    est.add_argument("--quantity", type=float, default=0)
    est.add_argument("--calls", type=int, default=1)
    est.add_argument("--input", type=int, default=0, help="input tokens per call, including cached")
    est.add_argument("--cached", type=int, default=0, help="cached input tokens per call")
    est.add_argument("--output", type=int, default=0, help="output tokens per call")
    est.add_argument("--hours", type=float, default=0)
    act = sub.add_parser("actual", help="record a billed amount")
    act.add_argument("--id", required=True)
    act.add_argument("--estimate")
    act.add_argument("--category", choices=["inference", "compute", "cloud"], default="inference", help="when there is no estimate")
    act.add_argument("--usd", type=float, required=True)
    act.add_argument("--reference", required=True)
    runs = sub.add_parser("import-run", help="record one benchmark batch as metered usage")
    runs.add_argument("runs", type=Path)
    runs.add_argument("--estimate")
    rep = sub.add_parser("report")
    rep.add_argument("--write", action="store_true", help=f"write {REPORT.relative_to(ROOT)}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ledger, config = costs.CostLedger(args.ledger), yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    try:
        if args.command == "refresh":
            return refresh(ledger, config)
        if args.command == "import-pack":
            return import_pack(ledger, args.path)
        if args.command == "price":
            added = ledger.append([costs.Price(at=costs.utc_now(), item=args.item, unit=args.unit, usd=args.usd, label=args.label,
                                               source=args.source, reference=args.reference)])
            print(f"added {len(added)} price rows")
            return 0
        if args.command == "estimate":
            return estimate(ledger, config, args)
        if args.command == "actual":
            return actual(ledger, args)
        if args.command == "import-run":
            return import_run(ledger, config, args)
        text = render(ledger.records(), config)
        if args.write:
            REPORT.write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0
    except (OSError, KeyError, ValueError, yaml.YAMLError) as exc:
        print(f"cost_ledger: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
