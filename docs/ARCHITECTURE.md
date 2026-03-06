# AttentionAtlas V1 Architecture

## Services

- `apps/api` (`FastAPI`)
  - Session lifecycle and adapter orchestration.
  - Real-time event streaming over WebSocket.
  - Control plane (`pause/resume/stop`, breakpoints).
  - Anomaly detection and persistence.
  - Replay, export/import bundles, retention administration.
- `apps/web` (`Next.js`)
  - Session launch and controls.
  - Live attention visualization.
  - Replay timeline scrubbing and parity checks.
- SDKs (`apps/sdk-python`, `apps/sdk-ts`)
  - Programmatic API access.

## Data Flow

1. `POST /v1/sessions` creates a session and starts the background runner.
2. Adapter emits per-token outputs with layer/head attention slices.
3. Runner emits:
   - `token_step`
   - `attention_frame`
   - `anomaly_event` (optional)
   - `session_status` / `control_state`
4. Events are streamed to clients and persisted to JSONL.
5. On completion/cancel/failure, JSONL is compacted to Parquet.
6. Replay endpoint serves filtered timeline windows for UI step-through.

## Runtime Controls

- Session controls mutate runtime state and persisted control metadata:
  - pause/resume gates token progression.
  - stop requests graceful cancellation.
  - breakpoints can trigger pause by token index or anomaly type.

## Recovery and Retention

- On startup, interrupted in-flight sessions are marked failed with partial replay retained.
- Retention service removes expired/old completed sessions and orphan traces.

## Storage

- Metadata: Postgres/SQLite (`sessions`, `anomaly_rules`, `anomaly_events`).
- High-volume traces: `data/traces/<session-id>.jsonl` + `data/traces/<session-id>.parquet`.
- Bundles: tar.gz with `session.json`, `events.jsonl`, `anomalies.jsonl`, optional `trace.parquet`.

## Adapters

- `mock`: deterministic local/testing source.
- `transformers`: direct `output_attentions` extraction, robust across MHA/GQA/MQA tensor shapes.
- `vllm`: generation via vLLM with attention capture via native tensors or transformers sidecar fallback.
