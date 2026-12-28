# Shadow edits to the Market Mayhem brief

The Dec 27, 2026 brief asked for edits to "Module 3" and "Module 8". The prompt library has no modules, so both edits
target ADAM-11, the Market Mayhem brief. The live prompt does not change.

| Edit | Trial behavior |
|---|---|
| `shadow-edit-1` | Shows a one-row BLTC change since the prior session. Adds the recovery waterfall only if SOFR moved at least 10 bps or HY OAS moved at least 15 bps, up or down. |
| `shadow-edit-2` | Gives the stress command on Tuesday to Thursday. Attaches the full script on Monday and Friday. |

The triggers are JSONLogic rules in `assets/rules/market_mayhem_shadow_v1.json`. `core/credit_sentinel/stress_engine.py`
calculates every number, and the model only copies them.

## Run a trial

1. Add the session's SOFR and HY OAS to `data/stress_ledgers/BLTC.json`.
2. Render the trial prompt:

   ```python
   from prompt_library.shadow import render_shadow

   render_shadow("ADAM-11", {"as_of": "2026-12-28", "macro_snapshot_id": "...", "credit_tape_id": "..."},
                 ledger_id="BLTC-2026-12-23", edit_ids=["shadow-edit-1", "shadow-edit-2"])
   ```

3. Run the live and trial prompts on the same inputs. If `appendix` is set, attach it after the trial reply.
4. Record the scores and output token counts as a shadow run on the message board.

## Promotion

An edit needs three passing shadow runs in a row and an operator's sign-off. The brief expects about 32% fewer tokens from
all three edits together. That has not been measured.

The brief's deal terms for BLTC are not tied to a filing, so its results are tagged `[MODEL EST.]`.
