from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from attention_atlas.api.deps import get_runtime_hub, get_session_manager, get_trace_storage
from attention_atlas.db import get_db
from attention_atlas.models import AnomalyEventModel, RuleType, SessionModel, SessionStatus
from attention_atlas.schemas import ImportSessionResponse, ReplayResponse, SessionControlRequest, SessionCreateRequest, SessionResponse
from attention_atlas.services.metrics import session_created_total
from attention_atlas.services.session_manager import SessionManager
from attention_atlas.services.storage import TraceStorage
from attention_atlas.services.stream import RuntimeHub

router = APIRouter(prefix="/sessions", tags=["sessions"])


def _to_response(row: SessionModel) -> SessionResponse:
    return SessionResponse(
        id=row.id,
        model=row.model_name,
        adapter=row.adapter,
        capture_mode=row.capture_mode,
        status=row.status.value,
        max_tokens=row.max_tokens,
        current_token_index=row.current_token_index,
        last_event_index=row.last_event_index,
        created_at=row.created_at,
        updated_at=row.updated_at,
        started_at=row.started_at,
        completed_at=row.completed_at,
        trace_parquet_path=row.trace_parquet_path,
        error_message=row.error_message,
    )


@router.post("", response_model=SessionResponse)
async def create_session(
    payload: SessionCreateRequest,
    db: AsyncSession = Depends(get_db),
    session_manager: SessionManager = Depends(get_session_manager),
) -> SessionResponse:
    control_json = {
        "paused": False,
        "stop_requested": False,
        "breakpoints_token_indices": payload.breakpoints_token_indices,
        "break_on_anomaly_types": payload.break_on_anomaly_types,
    }

    expires_at = None
    retention_hours = payload.metadata.get("retention_hours") if isinstance(payload.metadata, dict) else None
    if isinstance(retention_hours, (int, float)) and retention_hours > 0:
        expires_at = datetime.now(timezone.utc) + timedelta(hours=float(retention_hours))

    row = SessionModel(
        model_name=payload.model,
        adapter=payload.adapter,
        capture_mode=payload.capture_mode,
        prompt=payload.prompt,
        status=SessionStatus.pending,
        max_tokens=payload.max_tokens,
        metadata_json=payload.metadata,
        adapter_config_json=payload.adapter_config,
        control_json=control_json,
        expires_at=expires_at,
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)

    session_created_total.inc()
    await session_manager.start(row.id)
    return _to_response(row)


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session(session_id: UUID, db: AsyncSession = Depends(get_db)) -> SessionResponse:
    row = await db.get(SessionModel, session_id)
    if row is None:
        raise HTTPException(status_code=404, detail="session_not_found")
    return _to_response(row)


@router.post("/{session_id}/control", response_model=SessionResponse)
async def control_session(
    session_id: UUID,
    payload: SessionControlRequest,
    db: AsyncSession = Depends(get_db),
    session_manager: SessionManager = Depends(get_session_manager),
) -> SessionResponse:
    row = await db.get(SessionModel, session_id)
    if row is None:
        raise HTTPException(status_code=404, detail="session_not_found")

    if payload.action == "pause":
        await session_manager.pause(session_id)
    elif payload.action == "resume":
        await session_manager.resume(session_id)
    elif payload.action == "stop":
        await session_manager.stop(session_id)
    elif payload.action == "set_breakpoints":
        await session_manager.set_breakpoints(session_id, payload.token_indices, payload.anomaly_types)
    elif payload.action == "clear_breakpoints":
        await session_manager.clear_breakpoints(session_id)

    await db.refresh(row)
    return _to_response(row)


@router.get("/{session_id}/replay", response_model=ReplayResponse)
async def replay_session(
    session_id: UUID,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=200, ge=1, le=5000),
    from_event_index: int | None = Query(default=None),
    to_event_index: int | None = Query(default=None),
    event_type: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
    trace_storage: TraceStorage = Depends(get_trace_storage),
) -> ReplayResponse:
    row = await db.get(SessionModel, session_id)
    if row is None:
        raise HTTPException(status_code=404, detail="session_not_found")

    all_events = trace_storage.read_all_events(session_id=session_id)
    if from_event_index is not None:
        all_events = [ev for ev in all_events if int(ev.get("event_index", -1)) >= from_event_index]
    if to_event_index is not None:
        all_events = [ev for ev in all_events if int(ev.get("event_index", -1)) <= to_event_index]
    if event_type is not None:
        all_events = [ev for ev in all_events if ev.get("event_type") == event_type]

    total = len(all_events)
    start = max(0, (page - 1) * page_size)
    end = start + page_size
    events = all_events[start:end]

    return ReplayResponse(
        session_id=session_id,
        page=page,
        page_size=page_size,
        total_events=total,
        events=events,
    )


@router.get("/{session_id}/anomalies")
async def list_session_anomalies(session_id: UUID, db: AsyncSession = Depends(get_db)) -> list[dict]:
    row = await db.get(SessionModel, session_id)
    if row is None:
        raise HTTPException(status_code=404, detail="session_not_found")

    result = await db.execute(
        select(AnomalyEventModel).where(AnomalyEventModel.session_id == session_id).order_by(AnomalyEventModel.event_index.asc())
    )
    anomaly_rows = result.scalars().all()
    return [
        {
            "id": anomaly.id,
            "session_id": str(anomaly.session_id),
            "event_index": anomaly.event_index,
            "type": anomaly.type.value,
            "severity": anomaly.severity,
            "confidence": anomaly.confidence,
            "evidence": anomaly.evidence,
            "created_at": anomaly.created_at.isoformat(),
        }
        for anomaly in anomaly_rows
    ]


@router.get("/{session_id}/export")
async def export_session_bundle(
    session_id: UUID,
    db: AsyncSession = Depends(get_db),
    trace_storage: TraceStorage = Depends(get_trace_storage),
) -> Response:
    row = await db.get(SessionModel, session_id)
    if row is None:
        raise HTTPException(status_code=404, detail="session_not_found")

    events = trace_storage.read_all_events(session_id)
    result = await db.execute(
        select(AnomalyEventModel).where(AnomalyEventModel.session_id == session_id).order_by(AnomalyEventModel.event_index.asc())
    )
    anomalies = [
        {
            "id": anomaly.id,
            "event_index": anomaly.event_index,
            "type": anomaly.type.value,
            "severity": anomaly.severity,
            "confidence": anomaly.confidence,
            "evidence": anomaly.evidence,
            "created_at": anomaly.created_at.isoformat(),
        }
        for anomaly in result.scalars().all()
    ]

    bundle = trace_storage.export_bundle(
        session_payload={
            "model": row.model_name,
            "adapter": row.adapter,
            "capture_mode": row.capture_mode,
            "prompt": row.prompt,
            "max_tokens": row.max_tokens,
            "metadata": row.metadata_json,
            "adapter_config": row.adapter_config_json,
            "control": row.control_json,
            "status": row.status.value,
            "trace_parquet_path": row.trace_parquet_path,
            "error_message": row.error_message,
            "current_token_index": row.current_token_index,
            "last_event_index": row.last_event_index,
        },
        anomalies=anomalies,
        events=events,
        session_id=session_id,
    )

    return Response(
        content=bundle,
        media_type="application/gzip",
        headers={"Content-Disposition": f"attachment; filename=attentionatlas-session-{session_id}.tar.gz"},
    )


@router.post("/import", response_model=ImportSessionResponse)
async def import_session_bundle(
    request: Request,
    db: AsyncSession = Depends(get_db),
    trace_storage: TraceStorage = Depends(get_trace_storage),
) -> ImportSessionResponse:
    payload = await request.body()
    if not payload:
        raise HTTPException(status_code=400, detail="bundle_payload_required")

    imported_session = SessionModel(
        model_name="imported",
        adapter="mock",
        capture_mode="sampled",
        prompt="imported_session",
        status=SessionStatus.completed,
        max_tokens=1,
        metadata_json={},
        adapter_config_json={},
        control_json={"paused": False, "stop_requested": False},
        completed_at=datetime.now(timezone.utc),
    )
    db.add(imported_session)
    await db.commit()
    await db.refresh(imported_session)

    try:
        session_payload, anomalies, events = trace_storage.import_bundle(payload, imported_session.id)
    except Exception as exc:
        await db.delete(imported_session)
        await db.commit()
        raise HTTPException(status_code=400, detail=f"bundle_import_failed:{exc}") from exc

    imported_session.model_name = session_payload.get("model", imported_session.model_name)
    imported_session.adapter = session_payload.get("adapter", imported_session.adapter)
    imported_session.capture_mode = session_payload.get("capture_mode", imported_session.capture_mode)
    imported_session.prompt = session_payload.get("prompt", imported_session.prompt)
    imported_session.max_tokens = int(session_payload.get("max_tokens", imported_session.max_tokens))
    imported_session.metadata_json = session_payload.get("metadata", {})
    imported_session.adapter_config_json = session_payload.get("adapter_config", {})
    imported_session.control_json = session_payload.get("control", imported_session.control_json)
    imported_session.status = SessionStatus(session_payload.get("status", "completed"))
    imported_session.trace_jsonl_path = str(trace_storage.trace_jsonl_path(imported_session.id))
    imported_session.trace_parquet_path = str(trace_storage.trace_parquet_path(imported_session.id))
    imported_session.error_message = session_payload.get("error_message")
    imported_session.current_token_index = int(session_payload.get("current_token_index", -1))
    imported_session.last_event_index = int(session_payload.get("last_event_index", len(events) - 1))

    for anomaly in anomalies:
        anomaly_type = anomaly.get("type", "shift")
        db.add(
            AnomalyEventModel(
                session_id=imported_session.id,
                event_index=int(anomaly.get("event_index", -1)),
                type=RuleType(anomaly_type),
                severity=anomaly.get("severity", "medium"),
                confidence=float(anomaly.get("confidence", 0.5)),
                evidence=anomaly.get("evidence", {}),
            )
        )
    await db.commit()

    return ImportSessionResponse(
        imported_session_id=imported_session.id,
        imported_events=len(events),
        imported_anomalies=len(anomalies),
    )


@router.websocket("/{session_id}/stream")
async def stream_session(
    websocket: WebSocket,
    session_id: UUID,
    runtime_hub: RuntimeHub = Depends(get_runtime_hub),
):
    await websocket.accept()
    runtime = await runtime_hub.get_or_create(session_id)
    sub_id, queue = runtime.register(maxsize=2048)

    await websocket.send_json(
        {
            "version": "1.0",
            "event_type": "session_status",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "payload": {
                "status": "connected",
                "session_id": str(session_id),
                "paused": not runtime.pause_gate.is_set(),
                "stop_requested": runtime.stop_requested,
            },
        }
    )

    try:
        while True:
            batch = []
            try:
                first = await asyncio.wait_for(queue.get(), timeout=1.0)
                batch.append(first)
            except asyncio.TimeoutError:
                if runtime.finished:
                    break
                continue

            while len(batch) < 250 and not queue.empty():
                batch.append(queue.get_nowait())

            attention_events = [ev for ev in batch if ev.get("event_type") == "attention_frame"]
            non_attention_events = [ev for ev in batch if ev.get("event_type") != "attention_frame"]

            max_attention = 80
            if len(attention_events) > max_attention:
                stride = max(1, len(attention_events) // max_attention)
                attention_events = attention_events[::stride]
                status_event = {
                    "version": "1.0",
                    "event_type": "stream_status",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "payload": {
                        "sampling_stride": stride,
                        "dropped_frames": len(batch) - len(non_attention_events) - len(attention_events),
                    },
                }
                await websocket.send_json(status_event)

            for event in [*non_attention_events, *attention_events]:
                await websocket.send_json(event)

    except WebSocketDisconnect:
        pass
    finally:
        runtime.unregister(sub_id)
        await runtime_hub.close(session_id)
