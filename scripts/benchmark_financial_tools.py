#!/usr/bin/env python3
"""Score the financial tools against figures read by hand from SEC filings and worked examples.

Exits 4 on any wrong value. A value the filing states but the parser cannot return is a miss, not an error.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adam.core.tools import covenants, filings, waterfalls  # noqa: E402

SUITE = ROOT / "evals" / "financial_tools"
TOOLS = {"covenant_headroom": covenants.covenant_headroom, "apr_waterfall": waterfalls.apr_waterfall,
         "carry_waterfall": waterfalls.carry_waterfall, "management_fees": waterfalls.management_fees}


def _pick(result: Any, path: str) -> Any:
    for key in path.split("."):
        result = result[int(key)] if isinstance(result, list) else result[key]
    return result


def score(suite: Path = SUITE) -> dict[str, Any]:
    cases = json.loads((suite / "cases.json").read_text(encoding="utf-8"))
    correct, stated, wrong, missed = 0, 0, [], []
    for case in cases["filings"]:
        for item, millions in case["expected_usd_millions"].items():
            got = filings.parse_line_item(case["entity"], case["form"], item, facts_dir=suite / "companyfacts")
            label = f"{case['entity']} {case['form']} {item}"
            stated += millions is not None
            if got["value"] == (None if millions is None else millions * 1_000_000):
                correct += 1
            elif got["value"] is None:
                missed.append(f"{label}: {got['reason']}")
            else:
                wrong.append(f"{label}: got {got['value'] / 1e6:,.0f}, expected {millions}")
    examples = []
    for example in cases["worked_examples"]:
        result = TOOLS[example["tool"]](**example["args"])
        for path, expected in example["expected"].items():
            if abs(_pick(result, path) - expected) > 1e-6:
                examples.append(f"{example['name']} {path}: got {_pick(result, path)}, expected {expected}")
    return {"filing_checks": correct + len(wrong) + len(missed), "stated": stated, "wrong": wrong, "missed": missed,
            "worked_examples": len(cases["worked_examples"]), "wrong_examples": examples}


def main() -> int:
    result = score()
    print(f"Filing values: {result['filing_checks']} checked, {len(result['wrong'])} wrong, "
          f"{len(result['missed'])} of {result['stated']} stated values not returned")
    print(f"Worked examples: {result['worked_examples']} run, {len(result['wrong_examples'])} wrong figures")
    for kind in ("wrong", "missed", "wrong_examples"):
        for line in result[kind]:
            print(f"  {kind}: {line}")
    return 4 if result["wrong"] or result["wrong_examples"] else 0


if __name__ == "__main__":
    sys.exit(main())
