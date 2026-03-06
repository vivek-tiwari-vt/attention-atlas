# AttentionAtlas V1 (Web + API)

AttentionAtlas is a single-tenant, self-hosted platform for real-time transformer attention debugging.

## Monorepo Layout

- `apps/api`: FastAPI backend (sessions, stream, controls, replay, anomaly engine, retention, export/import)
- `apps/web`: Next.js UI (live heatmap, controls, breakpoints, replay timeline, parity checks)
- `apps/sdk-python`: Python SDK
- `apps/sdk-ts`: TypeScript SDK
- `apps/api/attention_atlas/benchmarks`: acceptance benchmark suite
- `apps/api/scripts`: real scenario runner scripts
- `data/traces`: JSONL + Parquet trace storage

## API Surface

- `POST /v1/sessions`
- `GET /v1/sessions/{id}`
- `POST /v1/sessions/{id}/control` (`pause|resume|stop|set_breakpoints|clear_breakpoints`)
- `WS /v1/sessions/{id}/stream`
- `GET /v1/sessions/{id}/replay`
- `GET /v1/sessions/{id}/anomalies`
- `POST /v1/anomaly-rules`
- `GET /v1/sessions/{id}/export`
- `POST /v1/sessions/import`
- `POST /v1/admin/retention/run`

## Implemented Features

- Real-time token and attention frame streaming.
- Layer/head filtering and sparse attention compression (`sparse-v1`).
- Step-through controls with pause/resume/stop and breakpoints.
- Replay timeline with event filtering and parity checks.
- Anomaly engine (`shift`, `dispersion`, `dead_zone`, `rot`) with model-aware baselines and cooldowns.
- Restart recovery guarantee: interrupted in-flight sessions are marked failed with partial replay preserved.
- Retention cleanup policy for expired/old sessions and orphan trace artifacts.
- Session bundle export/import for reproducible debugging handoffs.

## Adapters

- `mock`: deterministic local baseline for tests and demos.
- `transformers`: real attention extraction via `output_attentions`.
- `vllm`: real vLLM generation path with attention capture (native if available, otherwise transformers sidecar).

## Local Development

### API

```bash
cd apps/api
python -m pip install -e '.[dev]'
pytest -q
uvicorn attention_atlas.main:app --reload --host 0.0.0.0 --port 8000
```

### Web

```bash
cd apps/web
npm install
npm run dev
```

### Docker

```bash
make up
```

## Benchmarks and Scenario Demos

### Acceptance benchmarks

```bash
cd apps/api
python benchmarks/run_benchmarks.py
```

### Real scenarios

```bash
cd apps/api
python scripts/run_real_scenarios.py
```

## CI and Locking

- CI workflow: `.github/workflows/ci.yml`
- Python lock file: `apps/api/requirements.lock`
- Node lock file: `apps/web/package-lock.json`
