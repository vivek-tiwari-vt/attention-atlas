import time


def _wait_until_terminal(test_client, session_id: str, timeout_s: float = 20) -> str:
    deadline = time.time() + timeout_s
    status = "pending"
    while time.time() < deadline and status not in {"completed", "failed", "canceled"}:
        status_resp = test_client.get(f"/v1/sessions/{session_id}")
        assert status_resp.status_code == 200
        status = status_resp.json()["status"]
        if status == "paused":
            control_resp = test_client.post(
                f"/v1/sessions/{session_id}/control",
                json={"action": "resume", "token_indices": [], "anomaly_types": []},
            )
            assert control_resp.status_code == 200
        time.sleep(0.1)
    return status


def test_session_flow_with_controls_and_bundle_roundtrip(test_client):
    create_resp = test_client.post(
        "/v1/sessions",
        json={
            "model": "mock-model",
            "prompt": "summarize this",
            "adapter": "mock",
            "capture_mode": "sampled",
            "max_tokens": 12,
            "adapter_config": {"num_layers": 3, "num_heads": 2, "seed": 1, "latency_s": 0.01},
            "metadata": {"max_attention_frames": 16},
            "breakpoints_token_indices": [3],
            "break_on_anomaly_types": [],
        },
    )
    assert create_resp.status_code == 200
    session = create_resp.json()

    # exercise explicit controls while session runs
    pause_resp = test_client.post(
        f"/v1/sessions/{session['id']}/control",
        json={"action": "pause", "token_indices": [], "anomaly_types": []},
    )
    assert pause_resp.status_code == 200

    resume_resp = test_client.post(
        f"/v1/sessions/{session['id']}/control",
        json={"action": "resume", "token_indices": [], "anomaly_types": []},
    )
    assert resume_resp.status_code == 200

    bp_resp = test_client.post(
        f"/v1/sessions/{session['id']}/control",
        json={"action": "set_breakpoints", "token_indices": [5], "anomaly_types": []},
    )
    assert bp_resp.status_code == 200

    status = _wait_until_terminal(test_client, session["id"])
    assert status in {"completed", "failed", "canceled"}

    replay_resp = test_client.get(f"/v1/sessions/{session['id']}/replay?page=1&page_size=500")
    assert replay_resp.status_code == 200
    replay_body = replay_resp.json()
    assert replay_body["total_events"] > 0

    filtered_replay = test_client.get(f"/v1/sessions/{session['id']}/replay?page=1&page_size=500&event_type=token_step")
    assert filtered_replay.status_code == 200
    assert all(ev["event_type"] == "token_step" for ev in filtered_replay.json()["events"])

    anomalies_resp = test_client.get(f"/v1/sessions/{session['id']}/anomalies")
    assert anomalies_resp.status_code == 200
    assert isinstance(anomalies_resp.json(), list)

    export_resp = test_client.get(f"/v1/sessions/{session['id']}/export")
    assert export_resp.status_code == 200
    assert len(export_resp.content) > 0

    import_resp = test_client.post("/v1/sessions/import", content=export_resp.content, headers={"Content-Type": "application/gzip"})
    assert import_resp.status_code == 200
    imported = import_resp.json()
    assert imported["imported_events"] > 0

    imported_session = test_client.get(f"/v1/sessions/{imported['imported_session_id']}")
    assert imported_session.status_code == 200
