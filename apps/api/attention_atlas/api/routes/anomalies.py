from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from attention_atlas.db import get_db
from attention_atlas.models import AnomalyEventModel, AnomalyRuleModel, RuleType, SessionModel
from attention_atlas.schemas import (
    AnomalyEventResponse,
    AnomalyRuleCreateRequest,
    AnomalyRuleResponse,
)

router = APIRouter(prefix="/anomaly-rules", tags=["anomalies"])


@router.post("", response_model=AnomalyRuleResponse)
async def create_anomaly_rule(payload: AnomalyRuleCreateRequest, db: AsyncSession = Depends(get_db)) -> AnomalyRuleResponse:
    row = AnomalyRuleModel(
        name=payload.name,
        type=RuleType(payload.type),
        severity=payload.severity,
        thresholds=payload.thresholds,
        enabled=payload.enabled,
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return AnomalyRuleResponse(
        id=row.id,
        name=row.name,
        type=row.type.value,
        severity=row.severity,
        thresholds=row.thresholds,
        enabled=row.enabled,
        created_at=row.created_at,
    )


@router.get("", response_model=list[AnomalyRuleResponse])
async def list_anomaly_rules(db: AsyncSession = Depends(get_db)) -> list[AnomalyRuleResponse]:
    result = await db.execute(select(AnomalyRuleModel).order_by(AnomalyRuleModel.id.asc()))
    rows = result.scalars().all()
    return [
        AnomalyRuleResponse(
            id=row.id,
            name=row.name,
            type=row.type.value,
            severity=row.severity,
            thresholds=row.thresholds,
            enabled=row.enabled,
            created_at=row.created_at,
        )
        for row in rows
    ]


@router.get("/sessions/{session_id}/events", response_model=list[AnomalyEventResponse], tags=["sessions"])
async def list_session_anomalies(session_id: UUID, db: AsyncSession = Depends(get_db)) -> list[AnomalyEventResponse]:
    session_row = await db.get(SessionModel, session_id)
    if session_row is None:
        raise HTTPException(status_code=404, detail="session_not_found")

    result = await db.execute(
        select(AnomalyEventModel).where(AnomalyEventModel.session_id == session_id).order_by(AnomalyEventModel.event_index.asc())
    )
    rows = result.scalars().all()
    return [
        AnomalyEventResponse(
            id=row.id,
            session_id=row.session_id,
            event_index=row.event_index,
            type=row.type.value,
            severity=row.severity,
            confidence=row.confidence,
            evidence=row.evidence,
            created_at=row.created_at,
        )
        for row in rows
    ]
