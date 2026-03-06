from __future__ import annotations

import time
from datetime import datetime
from statistics import median


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(0.95 * (len(ordered) - 1))
    return ordered[idx]


def run_acceptance_benchmark(test_client) -> dict:
    configured_latency_s = 0.03
    configured_latency_ms = configured_latency_s * 1000.0
    payload = {
        "model": "benchmark-model",
        "prompt": "Benchmark attention pipeline stability over tokens",
        "adapter": "mock",
        "capture_mode": "sampled",
        "max_tokens": 32,
        "adapter_config": {"num_layers": 3, "num_heads": 3, "latency_s": configured_latency_s, "seed": 7},
        "metadata": {"max_attention_frames": 64},
    }

    start = time.perf_counter()
    create_resp = test_client.post("/v1/sessions", json=payload)
    create_resp.raise_for_status()
    session = create_resp.json()

    deadline = time.time() + 30
    while time.time() < deadline:
        status_resp = test_client.get(f"/v1/sessions/{session['id']}")
        status_resp.raise_for_status()
        body = status_resp.json()
        if body["status"] in {"completed", "failed", "canceled"}:
            break
        time.sleep(0.1)

    total_wall_ms = (time.perf_counter() - start) * 1000.0

    replay_load_start = time.perf_counter()
    replay_resp = test_client.get(f"/v1/sessions/{session['id']}/replay?page=1&page_size=5000")
    replay_resp.raise_for_status()
    replay = replay_resp.json()
    replay_load_ms = (time.perf_counter() - replay_load_start) * 1000.0

    events = replay["events"]
    token_events = [ev for ev in events if ev.get("event_type") == "token_step"]
    frame_events = [ev for ev in events if ev.get("event_type") == "attention_frame"]

    token_latencies = [float(ev["payload"].get("latency_ms", 0.0)) for ev in token_events]
    token_overhead_pct = [((lat - configured_latency_ms) / configured_latency_ms) * 100.0 for lat in token_latencies if configured_latency_ms > 0]
    median_token_overhead_pct = median(token_overhead_pct) if token_overhead_pct else 0.0
    p95_token_overhead_pct = _p95(token_overhead_pct)
    baseline_ms = configured_latency_ms * len(token_latencies)
    orchestration_overhead_pct = ((total_wall_ms - baseline_ms) / baseline_ms * 100.0) if baseline_ms > 0 else 0.0

    token_time_by_idx = {}
    for ev in token_events:
        token_idx = int(ev["payload"]["token_index"])
        ts = datetime.fromisoformat(ev["timestamp"])
        token_time_by_idx[token_idx] = ts

    stream_latencies = []
    for ev in frame_events:
        token_idx = int(ev["payload"]["token_index"])
        ts = datetime.fromisoformat(ev["timestamp"])
        if token_idx in token_time_by_idx:
            delta = (ts - token_time_by_idx[token_idx]).total_seconds() * 1000.0
            if delta >= 0:
                stream_latencies.append(delta)

    result = {
        "tokens": len(token_events),
        "median_token_latency_ms": median(token_latencies) if token_latencies else 0.0,
        "p95_token_latency_ms": _p95(token_latencies),
        "baseline_ms": baseline_ms,
        "total_wall_ms": total_wall_ms,
        "median_token_overhead_pct": median_token_overhead_pct,
        "p95_token_overhead_pct": p95_token_overhead_pct,
        "orchestration_overhead_pct": orchestration_overhead_pct,
        "p95_stream_latency_ms": _p95(stream_latencies),
        "replay_load_ms": replay_load_ms,
        "acceptance": {
            "overhead_median_under_5pct": median_token_overhead_pct < 5.0,
            "overhead_p95_under_10pct": p95_token_overhead_pct < 10.0,
            "stream_p95_under_250ms": _p95(stream_latencies) < 250.0,
            "replay_under_2s": replay_load_ms < 2000.0,
        },
    }
    return result
