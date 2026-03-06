from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID

import anyio

from attention_atlas.models import SessionModel, SessionStatus


async def _insert_session(session_maker, row: SessionModel) -> str:
    async with session_maker() as db:
        db.add(row)
        await db.commit()
        await db.refresh(row)
        return str(row.id)


async def _get_session(session_maker, session_id: str) -> SessionModel | None:
    async with session_maker() as db:
        return await db.get(SessionModel, UUID(session_id))


def test_restart_recovery_marks_interrupted_sessions(test_client):
    app = test_client.app

    session_id = anyio.run(
        _insert_session,
        app.state.session_manager.session_maker,
        SessionModel(
            model_name="recover-model",
            adapter="mock",
            capture_mode="sampled",
            prompt="recover",
            status=SessionStatus.running,
            max_tokens=8,
            metadata_json={},
            adapter_config_json={},
            control_json={"paused": False, "stop_requested": False},
        ),
    )

    recovered = anyio.run(app.state.session_manager.recover_interrupted_sessions)
    assert recovered >= 1

    row = anyio.run(_get_session, app.state.session_manager.session_maker, session_id)
    assert row is not None
    assert row.status == SessionStatus.failed
    assert row.error_message is not None


def test_retention_endpoint_removes_expired_sessions(test_client):
    app = test_client.app

    session_id = anyio.run(
        _insert_session,
        app.state.session_manager.session_maker,
        SessionModel(
            model_name="retention-model",
            adapter="mock",
            capture_mode="sampled",
            prompt="cleanup",
            status=SessionStatus.completed,
            max_tokens=8,
            metadata_json={},
            adapter_config_json={},
            control_json={"paused": False, "stop_requested": False},
            completed_at=datetime.now(timezone.utc) - timedelta(days=30),
        ),
    )

    # write traces so retention can delete artifacts
    trace_storage = app.state.trace_storage
    trace_storage.append_event(session_id=UUID(session_id), event={"event_type": "token_step", "payload": {}})

    resp = test_client.post("/v1/admin/retention/run")
    assert resp.status_code == 200
    body = resp.json()
    assert body["deleted_sessions"] >= 1
