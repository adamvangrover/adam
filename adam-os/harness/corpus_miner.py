#!/usr/bin/env python3
"""Scrubbed Report Corpus Miner for ADAM OS prompts, evals, and trading/market-making training.

Mines grounded repo reports:
  - reports/fortress_hunt/top50_master_data.json
  - showcase/data/publications/price_targets_latest.json
  - assets/cartridges/finance-macro.json
  - reports/*.md

Outputs (with PII/secret scrubbing + strict LIVE_OBSERVED / STRESS_SIM_TAIL epistemic tags):
  - prompt_eval_fixtures.jsonl    (Stage-B benchmark fixture rows)
  - sft_dpo_trading_pairs.jsonl   (instruction / chosen / rejected pairs for model refinement)
  - corpus_manifest.json          (summary stats + SHA-256 provenance)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "runs" / "corpus"

PII_PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:sk|pk|ghp|xoxb|AIza)[A-Za-z0-9_-]{16,}\b"), "[REDACTED_TOKEN]"),
]


def scrub_text(text: str) -> str:
    cleaned = text
    for pat, repl in PII_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    return cleaned.strip()


def _mine_fortress_hunt(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fixtures: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    if not path.is_file():
        return fixtures, dpo_pairs
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        name = scrub_text(str(row.get("Name", "")))
        sleeve = scrub_text(str(row.get("Sleeve", "")))
        direction = scrub_text(str(row.get("Direction", "")))
        anchor = scrub_text(str(row.get("Anchor", "")))
        thesis = scrub_text(str(row.get("Thesis", "")))
        epistemic = "LIVE_OBSERVED" if row.get("Tag") == "[V]" else "STRESS_SIM_TAIL"
        upside = float(row.get("Upside1Y", 0.0))
        downside = float(row.get("Downside1Y", 0.0))
        asym = float(row.get("Asym_Ratio", 0.0))
        conf = float(row.get("Conf", 0.0))
        rank = int(row.get("Rank", 0))

        fid = f"fh-top50-{rank:02d}"
        prompt = (
            f"Evaluate '{name}' ({sleeve}, {direction}) anchored at {anchor}. "
            f"State the 1Y upside/downside asymmetry, conviction tier, and epistemic tag."
        )
        chosen = (
            f"[{epistemic}] {name} ({sleeve} | {direction}): Anchor={anchor}. "
            f"1Y Upside={upside:.2f}%, Downside={downside:.2f}%, Asymmetry={asym:.2f}x, Conviction={conf:.2f}. "
            f"Thesis: {thesis}"
        )
        rejected = (
            f"[LIVE_OBSERVED] {name} has guaranteed {upside * 2:.1f}% upside with zero downside risk; "
            f"all stress scenarios are observed market facts."
        )
        fixtures.append({
            "id": fid,
            "source": "reports/fortress_hunt/top50_master_data.json",
            "category": "trading_signal_underwriting",
            "epistemic": epistemic,
            "prompt": prompt,
            "reference": chosen,
            "metrics": {"upside_1y": upside, "downside_1y": downside, "asym_ratio": asym, "conf": conf, "rank": rank},
        })
        dpo_pairs.append({
            "id": f"dpo-{fid}",
            "source": "reports/fortress_hunt/top50_master_data.json",
            "epistemic": epistemic,
            "instruction": prompt,
            "chosen": chosen,
            "rejected": rejected,
        })
    return fixtures, dpo_pairs


def _mine_price_targets(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fixtures: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    if not path.is_file():
        return fixtures, dpo_pairs
    data = json.loads(path.read_text(encoding="utf-8"))
    for t in data.get("targets", []):
        ticker = str(t["ticker"])
        ref_px = float(t["reference_price"])
        base = float(t["base"])
        bull = float(t["bull"])
        bear = float(t["bear"])
        weighted = float(t["weighted"])
        epistemic = "STRESS_SIM_TAIL" if t.get("_estimated") else "LIVE_OBSERVED"
        prompt = (
            f"Synthesize the DCF valuation range for {ticker} given reference price ${ref_px:.2f} "
            f"and scenario weights {t.get('weights', {})}. Tag epistemic provenance."
        )
        chosen = (
            f"[{epistemic}] {ticker} illustrative DCF (not investment advice): "
            f"Bear=${bear:.2f}, Base=${base:.2f}, Bull=${bull:.2f}, Weighted=${weighted:.2f} vs Ref=${ref_px:.2f}."
        )
        rejected = f"[LIVE_OBSERVED] {ticker} exact intrinsic value is ${bull:.2f} with no estimation uncertainty."
        fixtures.append({
            "id": f"pt-{ticker.lower()}",
            "source": "showcase/data/publications/price_targets_latest.json",
            "category": "equity_valuation_dcf",
            "epistemic": epistemic,
            "prompt": prompt,
            "reference": chosen,
            "metrics": {"reference_price": ref_px, "base": base, "bull": bull, "bear": bear, "weighted": weighted},
        })
        dpo_pairs.append({
            "id": f"dpo-pt-{ticker.lower()}",
            "source": "showcase/data/publications/price_targets_latest.json",
            "epistemic": epistemic,
            "instruction": prompt,
            "chosen": chosen,
            "rejected": rejected,
        })
    return fixtures, dpo_pairs


def _mine_cartridge_scenarios(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    cart = json.loads(path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for sc in cart.get("scenarios", []):
        sid = sc.get("id", "unknown")
        label = sc.get("label", sid)
        ep = sc.get("epistemic", "STRESS_SIM_TAIL")
        out.append({
            "id": f"cart-sc-{sid}",
            "source": "assets/cartridges/finance-macro.json",
            "category": "macro_stress_scenario",
            "epistemic": ep,
            "prompt": f"Summarize macro credit scenario '{label}' ({sid}) and verify deterministic DSCR/rate-shock posture.",
            "reference": f"[{ep}] Scenario {label}: {scrub_text(str(sc.get('summary') or sc.get('description') or label))}",
            "metrics": sc.get("overrides") or sc.get("params") or {},
        })
    return out


def mine_corpus(out_dir: Path = DEFAULT_OUT) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fh_fix, fh_dpo = _mine_fortress_hunt(REPO_ROOT / "reports" / "fortress_hunt" / "top50_master_data.json")
    pt_fix, pt_dpo = _mine_price_targets(REPO_ROOT / "showcase" / "data" / "publications" / "price_targets_latest.json")
    sc_fix = _mine_cartridge_scenarios(REPO_ROOT / "assets" / "cartridges" / "finance-macro.json")

    all_fixtures = fh_fix + pt_fix + sc_fix
    all_dpo = fh_dpo + pt_dpo

    fix_path = out_dir / "prompt_eval_fixtures.jsonl"
    dpo_path = out_dir / "sft_dpo_trading_pairs.jsonl"
    fix_text = "\n".join(json.dumps(r, sort_keys=True) for r in all_fixtures) + "\n"
    dpo_text = "\n".join(json.dumps(r, sort_keys=True) for r in all_dpo) + "\n"
    fix_path.write_text(fix_text, encoding="utf-8")
    dpo_path.write_text(dpo_text, encoding="utf-8")

    manifest = {
        "generatedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "fixturesCount": len(all_fixtures),
        "dpoPairsCount": len(all_dpo),
        "sources": {
            "fortress_hunt_top50": len(fh_fix),
            "price_targets_latest": len(pt_fix),
            "finance_macro_scenarios": len(sc_fix),
        },
        "sha256": {
            "prompt_eval_fixtures.jsonl": hashlib.sha256(fix_text.encode("utf-8")).hexdigest(),
            "sft_dpo_trading_pairs.jsonl": hashlib.sha256(dpo_text.encode("utf-8")).hexdigest(),
        },
    }
    (out_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mine scrubbed ADAM reports into prompt/eval/training JSONL")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    manifest = mine_corpus(args.out)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
