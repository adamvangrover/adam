# Financial tools

Deterministic tools in `src/adam/core/tools/`, served by `server/mcp_server.py` and declared in `mcp.json`. When a tool
lacks an input or a source, it returns an error or a hold with a reason. It never returns a placeholder number.

| Tool | What it returns | Source or rules |
|---|---|---|
| `financial_statement_parser` | One line item from the latest stored 10-K or 10-Q, with its filing link and hash | `data/filings/companyfacts/`, `assets/rules/filing_line_items_v1.json` |
| `covenant_headroom_calculator` | PASS, HOLD or FAIL, and how far EBITDA can fall before each covenant is breached | `assets/covenants/<ruleset>.json` |
| `apr_waterfall_calculator` | Recovery and LGD per tranche for each enterprise value | inputs |
| `carry_waterfall_calculator` | LP and GP shares, unpaid pref, and clawback | inputs |
| `management_fee_calculator` | Fees less offsets, actual/365 | inputs |
| `evidence_registry_lookup` | Matching evidence and whether it can be used | `reports/market_mayhem/`, `state/observations.jsonl`, `data/` |
| `policy_gate_check` | ALLOW, ESCALATE_HITL or BLOCK_UNAUTHORIZED | `assets/rules/trade_policy_v1.json` |

## Filings

Only Micron (MU) and Microsoft (MSFT) are stored. Add others with:

```bash
SEC_USER_AGENT="Your Name you@example.com" python scripts/fetch_sec_filings.py TICKER
```

- A company must file XBRL statements with the SEC. Private borrowers do not, so BLTC-style obligors need another source.
- 10-Q values cover the quarter. Cash-flow items in second- and third-quarter 10-Qs are reported year to date, so
  EBITDA is often unavailable for those quarters.
- EBITDA is operating income plus depreciation and amortization, before any credit agreement add-backs.
- EBITDA is unavailable when a filing's depreciation totals disagree, or when it tags only rounded note amounts.
- Some companies tag a figure with their own name instead of a standard one. Add it under `company_line_items` in
  `filing_line_items_v1.json`, then run the fetch command again. Microsoft's depreciation is the only one so far. Its
  line is "Depreciation, amortization, and other", so its EBITDA includes that "other".
- Total debt includes finance leases. `optional_not_tagged` lists debt items the filing did not tag, so check those.

## Benchmark

```bash
python scripts/benchmark_financial_tools.py
```

This compares the tools with figures read by hand from eight companies' 10-Ks and 10-Qs, and with four worked examples.
The figures, filing links and working are in `evals/financial_tools/cases.json`. A wrong value fails CI. A value the
filing states but the parser cannot return is listed as missed. To add a company, read the expected values from the
filing itself, not from SEC company facts, because the parser uses that data.

## Covenants

Copy `assets/covenants/example-first-lien-v1.json`, enter the levels and caps from the credit agreement, record the
document hash, and set `illustrative` to `false`. The example file always holds. A cushion below `hitl_cushion_pct` also holds.

`fccr` is EBITDA divided by the interest expense you pass in. If the agreement defines fixed charges more broadly, pass
that total instead.

## Order gate

The shipped policy blocks every order. To turn it on, in a reviewed PR to `assets/rules/trade_policy_v1.json`:

1. Set `max_order_notional_usd` and `max_daily_notional_usd`.
2. Run `python scripts/sign_order_approval.py keygen --key ~/.adam/approver.pem` on your own machine, and add the public
   key it prints under `approvers`. Keep the private key away from agents, because anyone who has it can approve orders.

Each approval covers one exact order and expires after 15 minutes. The gate only decides; it does not send orders.
Used idempotency keys and daily totals are in `state/policy_gate_ledger.jsonl`, which is local to one machine. The daily
limit therefore applies per machine.
