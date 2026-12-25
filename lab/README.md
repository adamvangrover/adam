# lab/ — PATH B (research, simulation, calibration, shadow testing)

Canonical home for Path B work. Free iteration is allowed here; nothing in Path A (`src/adam/`, `core/`,
`services/`, ...) may import from `lab/`. Promote by copying into Path A with tests (ADR-001).

Run lab code in the isolated Compose profile: `docker compose -f deploy/compose.yml --profile lab up`
(`lab-sandbox`: no network, read-only mounts).

Sprint 0 ships no code here. Legacy labs (`research/`, `experimental/`, `tinker_lab/`, `core/experimental/`,
`prototype/`, `simulation_environment/`) are harvested in Sprint 1 per `config/canonical_tree.yaml`.

## Experiments

* `lab/swarm_priors/prior_response.py` — how MiroFish personas should respond to a prior from earlier runs
  (`context_only` / `herd` / `fade`) on the run-scoped board. Run
  `python -m lab.swarm_priors.prior_response --seeds 20`; outputs are `[MODEL_EST]`.
