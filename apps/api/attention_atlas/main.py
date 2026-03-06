from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import Response

from attention_atlas.api.routes import anomalies, health, sessions
from attention_atlas.api.routes.admin import retention as retention_routes
from attention_atlas.core.config import get_settings
from attention_atlas.db import Base, get_engine, get_sessionmaker
from attention_atlas.models import AnomalyRuleModel, RuleType
from attention_atlas.services.retention import RetentionService
from attention_atlas.services.session_manager import SessionManager
from attention_atlas.services.session_runner import SessionRunner
from attention_atlas.services.storage import TraceStorage
from attention_atlas.services.stream import RuntimeHub

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    trace_root = settings.trace_dir if settings.trace_dir.exists() else settings.local_trace_dir
    trace_storage = TraceStorage(trace_root)
    runtime_hub = RuntimeHub()
    session_maker = get_sessionmaker()
    runner = SessionRunner(session_maker=session_maker, trace_storage=trace_storage, runtime_hub=runtime_hub)
    manager = SessionManager(runner=runner, runtime_hub=runtime_hub, session_maker=session_maker)
    retention_service = RetentionService(
        session_maker=session_maker,
        trace_storage=trace_storage,
        retention_days=settings.retention_days,
    )

    await manager.recover_interrupted_sessions()
    if settings.retention_enabled:
        await retention_service.run()

    app.state.trace_storage = trace_storage
    app.state.runtime_hub = runtime_hub
    app.state.session_manager = manager
    app.state.retention_service = retention_service

    await _seed_default_rules(session_maker)
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://0.0.0.0:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(sessions.router, prefix=settings.api_prefix)
app.include_router(anomalies.router, prefix=settings.api_prefix)
app.include_router(retention_routes.router, prefix=settings.api_prefix)


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


async def _seed_default_rules(session_maker) -> None:
    defaults = [
        (
            "shift-default",
            RuleType.shift,
            "medium",
            {
                "distance_threshold": 0.2,
                "std_multiplier": 2.0,
                "cooldown_tokens": 3,
                "warmup": 4,
                "min_token_index": 2,
            },
        ),
        (
            "dispersion-default",
            RuleType.dispersion,
            "medium",
            {
                "max_entropy": 3.2,
                "min_entropy": 0.15,
                "cooldown_tokens": 2,
                "warmup": 6,
                "std_multiplier": 2.2,
                "min_token_index": 3,
            },
        ),
        (
            "dead-zone-default",
            RuleType.dead_zone,
            "high",
            {
                "tail_mass_min": 0.03,
                "tail_fraction": 0.2,
                "min_source_len": 24,
                "cooldown_tokens": 4,
                "min_token_index": 3,
            },
        ),
        (
            "rot-default",
            RuleType.rot,
            "medium",
            {
                "window": 8,
                "drift_threshold": 0.7,
                "min_tokens": 16,
                "cooldown_tokens": 6,
            },
        ),
    ]

    async with session_maker() as db:  # type: AsyncSession
        existing = await db.execute(select(AnomalyRuleModel.id).limit(1))
        if existing.scalar_one_or_none() is not None:
            return

        for name, rule_type, severity, thresholds in defaults:
            db.add(
                AnomalyRuleModel(
                    name=name,
                    type=rule_type,
                    severity=severity,
                    thresholds=thresholds,
                    enabled=True,
                )
            )
        await db.commit()
