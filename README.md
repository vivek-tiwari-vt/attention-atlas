# AttentionAtlas

AttentionAtlas is a self-hosted observability and debugging platform for transformer attention.
It captures attention in real time, streams it to an interactive UI, detects anomalies, supports step-through controls, and persists replayable traces.

## Why this project exists

Traditional LLM debugging only exposes input/output behavior.
AttentionAtlas adds runtime introspection so you can answer questions like:

- Which tokens actually influenced this generation step?
- Where did attention drift from relevant context?
- At which layer/head did behavior become unstable?
- Are long-context runs degrading over time?

## What is implemented

### Core capabilities

- Real-time session execution and live event streaming
- Token-level attention frame capture (layer/head aware)
- Layer/head filtering in UI heatmap
- Replay timeline with scrubbing and event inspection
- Anomaly detection for:
  - `shift`
  - `dispersion`
  - `dead_zone`
  - `rot`
- Runtime controls:
  - `pause`
  - `resume`
  - `stop`
  - token breakpoints
  - anomaly breakpoints

### Reliability and operations

- Session persistence in SQL database
- High-volume traces in JSONL + Parquet
- Startup recovery (interrupted in-flight sessions marked safely)
- Retention service for expired sessions and orphan traces
- Export/import session bundles for handoff and reproduction
- Metrics endpoint for observability

### Integrations

- Python SDK
- TypeScript SDK
- REST + WebSocket API
- Docker Compose stack

## Monorepo structure

```text
.
├── apps
│   ├── api
│   │   ├── attention_atlas          # FastAPI backend + domain services
│   │   ├── benchmarks               # runnable benchmark scripts
│   │   ├── scripts                  # runnable real-scenario demos
│   │   └── tests                    # API and service tests
│   ├── web                          # Next.js frontend
│   ├── sdk-python                   # Python client SDK
│   └── sdk-ts                       # TypeScript client SDK
├── docs
│   └── ARCHITECTURE.md
├── docker-compose.yml
└── Makefile
```

## API surface

### Sessions

- `POST /v1/sessions`
- `GET /v1/sessions/{id}`
- `POST /v1/sessions/{id}/control`
- `WS /v1/sessions/{id}/stream`
- `GET /v1/sessions/{id}/replay`
- `GET /v1/sessions/{id}/anomalies`
- `GET /v1/sessions/{id}/export`
- `POST /v1/sessions/import`

### Anomaly rules

- `POST /v1/anomaly-rules`
- `GET /v1/anomaly-rules`

### Admin

- `POST /v1/admin/retention/run`

### Health/Metrics

- `GET /health`
- `GET /metrics`

## Adapter support

### Working now

- `mock`: deterministic local adapter (recommended for initial verification)

### Implemented but dependency-gated

- `transformers`: requires `transformers` + `torch`
- `vllm`: requires `vllm` (and typically GPU/Linux environment)

## Local setup

## 1) Create and activate virtualenv

```bash
cd /Volumes/DATA/attention-atlas
python3 -m venv .venv
source .venv/bin/activate
```

## 2) Install API dependencies

```bash
cd apps/api
python -m pip install -e '.[dev]'
```

## 3) Run API

SQLite local mode:

```bash
ATTN_DATABASE_URL='sqlite+aiosqlite:////Volumes/DATA/attention-atlas/apps/api/dev.db' \
ATTN_TRACE_DIR='/Volumes/DATA/attention-atlas/data/traces' \
uvicorn attention_atlas.main:app --host 0.0.0.0 --port 8000
```

## 4) Run Web

```bash
cd /Volumes/DATA/attention-atlas/apps/web
npm install
NEXT_PUBLIC_API_BASE='http://localhost:8000/v1' \
NEXT_PUBLIC_WS_BASE='ws://localhost:8000/v1' \
npm run dev -- --hostname 0.0.0.0 --port 3000
```

Open: `http://localhost:3000`

## Docker workflow

```bash
make up
```

## Testing

Run core suite:

```bash
cd apps/api
pytest -q
```

Run strict performance gate:

```bash
cd apps/api
ATTN_RUN_PERF=1 pytest -q tests/test_benchmarks.py::test_acceptance_thresholds
```

## Benchmarks and scenario demos

Acceptance benchmark:

```bash
cd apps/api
python benchmarks/run_benchmarks.py
```

Real scenario simulation:

```bash
cd apps/api
python scripts/run_real_scenarios.py
```

## Security and data hygiene

- `.env` is ignored
- local DB files are ignored
- generated build caches are ignored
- generated egg-info is ignored
- comprehensive guide PDFs are ignored

## Current known constraints

- `transformers` and `vllm` adapters fail if their runtime dependencies are not installed
- `vllm` may require a specific hardware/software stack to run efficiently
- frontend currently uses a single-page operational dashboard; UX refinements can be layered on top

## Next technical increments (recommended)

- Add explicit adapter environment diagnostics endpoint (`/v1/diagnostics/adapters`)
- Add per-model benchmark baselines and historical trend storage
- Add WebSocket auth + session ACLs for production multi-user mode
- Add Grafana dashboard provisioning for metrics

## License

Set your preferred license in this repository before public release.
