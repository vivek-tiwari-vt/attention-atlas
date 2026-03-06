from __future__ import annotations

from prometheus_client import Counter, Histogram

session_created_total = Counter("attentionatlas_sessions_created_total", "Total sessions created")
session_completed_total = Counter("attentionatlas_sessions_completed_total", "Total sessions completed", ["status"])
events_emitted_total = Counter("attentionatlas_events_emitted_total", "Total emitted events", ["event_type"])
stream_latency_ms = Histogram("attentionatlas_token_latency_ms", "Per token generation latency in ms")

