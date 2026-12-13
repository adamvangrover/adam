# deploy/ — canonical container topology

`deploy/compose.yml` replaces `docker-compose.yml`, `docker-compose.infra.yml` and `docker-compose.agents.yml`.
The three root files stay in place, deprecated (`docs/DEPRECATIONS.md` D-005).

| Profile | Services | Notes |
|---|---|---|
| `core` | `api`, `worker`, `core-engine` | Path A runtime. |
| `infra` | `db`, `timescaledb`, `qdrant`, `redis`, `temporal`, `neo4j` | Backing stores. |
| `swarm` | `system1_swarm`, `system2_dag`, `system3_quant` | System 1/2 agents and the quant service. |
| `ui` | `client`, `v24-dashboard` | Presentation only. |
| `lab` | `lab-sandbox` | Path B: `network_mode: none`, read-only `lab/` mount. |

```bash
docker compose -f deploy/compose.yml --profile core --profile infra up
docker compose -f deploy/compose.yml --profile swarm config   # validate one profile
```

Host ports: `core-engine` publishes `50051`. `system3_quant` still listens on `50051` inside its container
(its healthcheck uses that port). On the host it publishes `127.0.0.1:${ADAM_QUANT_PORT:-50052}` (loopback only), so
it does not collide with `core-engine` when profiles are combined. Legacy `docker-compose.agents.yml` keeps `50051:50051`.

The `live` adapter profile (`config/adapters.yaml`) binds `ComputeKernelPort` to
`src.adam.core.adapters.quant:QuantServiceKernel`, which POSTs to `system3_quant` at `$ADAM_QUANT_URL`, else
`http://127.0.0.1:${ADAM_QUANT_PORT:-50052}` (`/v1/pdil/evaluate`). It fails closed when the service is down; the
default `core` and the `offline`/`local` profiles never contact it.
The service is `src/api/quant_app.py` (`/health` and `/v1/pdil/evaluate` only), built by `deploy/Dockerfile.quant` from `uv.lock` with the `async-web` extra;
uvicorn listens on `50051`. `src/api/pdil_service.py` evaluates only a ruleset identical to the version pinned in
`config/trusted_manifest.json` (otherwise `422`), and `src/api/routers/pdil.py` rejects bodies over
`$ADAM_QUANT_MAX_BODY_BYTES` (default 1 MiB) with `413`.

Kill latch: every ADAM-built service runs `deploy/entrypoint_guard.sh`. The guard exits `2` (HOLD) without
starting the service when `/opt/adam/latch/.adam_halt` exists. The repo-root `.adam_halt` is mounted
read-only at that path; override the path with `ADAM_HALT_FILE`.
