# W3C PROV-O JSON-LD & JSONL Telemetry Reference Schema

## 1. Canonical `.jsonl` Market Variable Node Schema
Every market telemetry row in a `.jsonl` log must include all 6 required keys:
```json
{"variable_node": "SP500_Index", "market_level_value": "7722.60", "daily_pct_change": "+0.60%", "primary_model_target": "DCF", "epistemic_status": "VERIFIED", "context_provenance": "S&P Dow Jones / FactSet EOD Closing Tape ^GSPC (YYYY-MM-DD)"}
```
When merging intraday AFOS V3 snapshots (`17:28 EDT`) with EOD settlement tapes (`17:35 EDT`), preserve both records by suffixing the intraday node name (`_Spot_1728`, `_Par_CMT`, `_Intraday_Tape`, `_Settlement_Tape`) rather than overwriting.

## 2. Canonical `.jsonl` Execution Trace Schema
Every runtime step row must include all 8 required keys (backfill `"context_provenance"` if omitted by an upstream branch):
```json
{"timestamp": 1793142900.112, "step": "Init_ADAM_v30_1", "reasoning": "Initialize ADAM v30.1 Neuro-Symbolic Sovereign Risk Core daily brief generation loop", "tools_used": ["os", "market-mayhem-newsletter"], "compute_usage_tokens": 120, "prompt_context": "Generate W3C PROV-O brief", "runtime_ms": 10, "context_provenance": "ADAM System Telemetry (YYYY-MM-DDTHH:MM:SS-04:00)"}
```

## 3. Master W3C PROV-O JSON-LD Ledger Schema
```json
{
  "@context": "http://www.w3.org/ns/prov#",
  "ledger_id": "MM-V30.1-YYYYMMDD-SYSCORE",
  "timestamp": "YYYY-MM-DDTHH:MM:SS-04:00",
  "checkpoint_sync": "YYYY-MM-DDTHH:MM:SS-04:00",
  "system_status": "CRITICAL",
  "macro_regime": "PHYSICAL_OIL_PLATEAU_AI_SHORT_COVERING_SOFR_SPIKE",
  "bayesian_regime_priors": {
    "stagflationary_supply_shock": 0.55,
    "credit_dominance_hard_landing": 0.30,
    "diplomatic_oil_deescalation_squeeze": 0.15
  },
  "clearing_metrics": {},
  "quantitative_credit_stress": {},
  "headline_arena_forecasts_t5d": [],
  "adversarial_audit": {
    "red_team_passed": true,
    "missing_equations_remediated": true,
    "zero_trust_remediation_passed": true,
    "model_eval_score": 0.989
  }
}
```
