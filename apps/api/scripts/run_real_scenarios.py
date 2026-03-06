from __future__ import annotations

import json
import os
import tempfile
import time

from fastapi.testclient import TestClient

SCENARIOS = [
    {
        "name": "prompt-debugging",
        "prompt": "User asks for refund policy, but model should only use provided policy text. Detect distraction.",
        "adapter_config": {"seed": 3, "num_layers": 4, "num_heads": 4, "latency_s": 0.01},
    },
    {
        "name": "rag-failure-split",
        "prompt": "Retrieved docs include correct fact and distractors; answer should cite only authoritative snippet.",
        "adapter_config": {"seed": 9, "num_layers": 6, "num_heads": 4, "latency_s": 0.01},
    },
    {
        "name": "long-context-rot",
        "prompt": "Context has 80+ tokens of mixed details. Track when attention entropy drifts over time.",
        "adapter_config": {"seed": 11, "num_layers": 6, "num_heads": 6, "latency_s": 0.01},
    },
]


def run_scenario(client: TestClient, scenario: dict) -> dict:
    resp = client.post(
        "/v1/sessions",
        json={
            "model": "mock-model",
            "prompt": scenario["prompt"],
            "adapter": "mock",
            "capture_mode": "sampled",
            "max_tokens": 28,
            "adapter_config": scenario["adapter_config"],
            "metadata": {"max_attention_frames": 96},
            "breakpoints_token_indices": [10],
            "break_on_anomaly_types": ["rot"],
        },
    )
    resp.raise_for_status()
    session = resp.json()

    deadline = time.time() + 20
    while time.time() < deadline:
        body = client.get(f"/v1/sessions/{session['id']}").json()
        if body["status"] == "paused":
            client.post(f"/v1/sessions/{session['id']}/control", json={"action": "resume", "token_indices": [], "anomaly_types": []})
        if body["status"] in {"completed", "failed", "canceled"}:
            break
        time.sleep(0.1)

    replay = client.get(f"/v1/sessions/{session['id']}/replay?page=1&page_size=5000").json()
    anomalies = client.get(f"/v1/sessions/{session['id']}/anomalies").json()

    return {
        "scenario": scenario["name"],
        "session_id": session["id"],
        "status": client.get(f"/v1/sessions/{session['id']}").json()["status"],
        "tokens": len([ev for ev in replay["events"] if ev.get("event_type") == "token_step"]),
        "attention_frames": len([ev for ev in replay["events"] if ev.get("event_type") == "attention_frame"]),
        "anomaly_count": len(anomalies),
        "anomaly_types": sorted({item.get("type") for item in anomalies}),
    }


if __name__ == "__main__":
    tmp_dir = tempfile.mkdtemp(prefix="attentionatlas-scenarios-")
    os.environ["ATTN_DATABASE_URL"] = f"sqlite+aiosqlite:///{tmp_dir}/scenarios.db"
    trace_dir = f"{tmp_dir}/traces"
    os.makedirs(trace_dir, exist_ok=True)
    os.environ["ATTN_TRACE_DIR"] = trace_dir

    from attention_atlas.core.config import get_settings

    get_settings.cache_clear()
    from attention_atlas.main import app

    results = []
    with TestClient(app) as client:
        for scenario in SCENARIOS:
            results.append(run_scenario(client, scenario))

    print(json.dumps({"scenarios": results}, indent=2))
