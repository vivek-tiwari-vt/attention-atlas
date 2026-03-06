from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class SessionCreateRequest(BaseModel):
    model: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    adapter: Literal["mock", "transformers", "vllm"] = "mock"
    adapter_config: dict[str, Any] = Field(default_factory=dict)
    capture_mode: Literal["full", "sampled"] = "sampled"
    max_tokens: int = Field(default=64, ge=1, le=2048)
    metadata: dict[str, Any] = Field(default_factory=dict)
    breakpoints_token_indices: list[int] = Field(default_factory=list)
    break_on_anomaly_types: list[Literal["shift", "dispersion", "dead_zone", "rot"]] = Field(default_factory=list)


class SessionResponse(BaseModel):
    id: UUID
    model: str
    adapter: str
    capture_mode: str
    status: str
    max_tokens: int
    current_token_index: int
    last_event_index: int
    created_at: datetime
    updated_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    trace_parquet_path: str | None = None
    error_message: str | None = None


class SessionControlRequest(BaseModel):
    action: Literal["pause", "resume", "stop", "set_breakpoints", "clear_breakpoints"]
    token_indices: list[int] = Field(default_factory=list)
    anomaly_types: list[Literal["shift", "dispersion", "dead_zone", "rot"]] = Field(default_factory=list)


class ReplayResponse(BaseModel):
    session_id: UUID
    page: int
    page_size: int
    total_events: int
    events: list[dict[str, Any]]


class ImportSessionResponse(BaseModel):
    imported_session_id: UUID
    imported_events: int
    imported_anomalies: int


class RetentionRunResponse(BaseModel):
    deleted_sessions: int
    deleted_traces: int


class AnomalyRuleCreateRequest(BaseModel):
    name: str = Field(min_length=1)
    type: Literal["shift", "dispersion", "dead_zone", "rot"]
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    thresholds: dict[str, float] = Field(default_factory=dict)
    enabled: bool = True


class AnomalyRuleResponse(BaseModel):
    id: int
    name: str
    type: str
    severity: str
    thresholds: dict[str, float]
    enabled: bool
    created_at: datetime


class AnomalyEventResponse(BaseModel):
    id: int
    session_id: UUID
    event_index: int
    type: str
    severity: str
    confidence: float
    evidence: dict[str, Any]
    created_at: datetime


class Span(BaseModel):
    start: int
    end: int


class SparseWeights(BaseModel):
    encoding: Literal["sparse-v1"] = "sparse-v1"
    shape: list[int]
    indices: list[int]
    values: list[float]


class StreamEvent(BaseModel):
    version: Literal["1.0"] = "1.0"
    event_type: Literal[
        "token_step",
        "attention_frame",
        "anomaly_event",
        "stream_status",
        "session_status",
        "control_state",
    ]
    timestamp: datetime
    payload: dict[str, Any]
