from __future__ import annotations

from fastapi import APIRouter, Depends

from attention_atlas.api.deps import get_retention_service
from attention_atlas.schemas import RetentionRunResponse
from attention_atlas.services.retention import RetentionService

router = APIRouter(prefix="/admin/retention", tags=["admin"])


@router.post("/run", response_model=RetentionRunResponse)
async def run_retention(retention_service: RetentionService = Depends(get_retention_service)) -> RetentionRunResponse:
    deleted_sessions, deleted_traces = await retention_service.run()
    return RetentionRunResponse(deleted_sessions=deleted_sessions, deleted_traces=deleted_traces)
