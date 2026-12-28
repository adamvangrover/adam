# Cost ledger

`state/cost_ledger.jsonl` is an append-only, hash-chained list of prices, estimates and actual costs. Old prices are
never overwritten. [`COST_REPORT.md`](COST_REPORT.md) is the readable version.

## Labels

| Label | Meaning |
|---|---|
| `observed` | A public price list or an invoice shows it |
| `supplied` | Someone gave us the number and nobody has checked it, such as the model registry or a pasted pack |
| `metered` | Provider token counts multiplied by list price. Close to the bill, but not the bill |
| `estimated` | Our own forecast, shown as `[MODEL EST.]` |

`config/cost_sources.yaml` sets which source an estimate uses when several disagree. The range on each estimate covers all of them.

## The loop

1. **Refresh prices:** `python scripts/cost_ledger.py refresh`. Model prices come from OpenRouter's public list, and
   virtual machine prices from Azure's. Use `price` to add one you looked up yourself.
2. **Estimate before the run:** `estimate --id ... --model ... --calls ... --input ... --output ...`, or `--vm ... --hours ...`.
3. **Record what happened:** `import-run` for benchmark token counts, or `actual` for an invoice. An invoice replaces a
   metered figure when scoring.
4. **Read the score:** `report --write` updates the average error, the bias, and how much of each miss came from usage or price.

After at least 10 scored estimates in a category, the tool can start scaling new ones by the typical ratio of actual to
estimated cost. It does so only if that scaling would have reduced the error on estimates it had not seen.

## Limits

- Estimates use standard rates. They leave out long-context, batch, cache-write and tool charges.
- OpenRouter is a reseller. Its prices matched the Anthropic, OpenAI and xAI pages for the models checked on 2026-12-27.
  Gemini 4 prices were not checked against Google's page.
- Self-hosted models have no token price. Estimate them by machine hours.
- The ledger does not change `evals/model_registry.yaml` or model routing.
