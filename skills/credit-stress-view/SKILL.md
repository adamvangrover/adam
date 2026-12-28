---
name: credit-stress-view
description: Shows how the latest SOFR and high-yield spread moves change an obligor's first-lien rate, coverage, cash flow and recovery. Use when a market brief, newsletter or credit note covers BLTC, or when asked to rerun its capital-structure stress.
---

# Credit stress view

From the repository root, run:

```bash
python -m core.credit_sentinel.stress_engine --ledger BLTC
```

- For a brief with its own date, add `--as-of YYYY-MM-DD` with that date. Otherwise the command uses today and could show later market data.
- In a brief, use this for the whole BLTC stress section, even if another skill has its own BLTC table or script.
- Copy the output exactly. Do not recalculate it, and do not add a recovery waterfall it did not print.
- Say what moved in one or two sentences.
- Include the command. On Monday and Friday, also link `core/credit_sentinel/stress_engine.py`. Do not paste its code.
- If the command fails, say the stress view is unavailable and give the error. Do not estimate the numbers.
