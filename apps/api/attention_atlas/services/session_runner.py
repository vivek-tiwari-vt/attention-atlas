from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from attention_atlas.models import AnomalyEventModel, AnomalyRuleModel, RuleType, SessionModel, SessionStatus
from attention_atlas.services.adapters import create_adapter
from attention_atlas.services.anomaly_engine import AnomalyEngine
from attention_atlas.services.metrics import events_emitted_total, session_completed_total, stream_latency_ms
from attention_atlas.services.storage import TraceStorage
from attention_atlas.services.stream import RuntimeHub, SessionRuntime
from attention_atlas.services.weights import compute_entropy, sparse_compress


class SessionRunner:
    def __init__(
        self,
        session_maker: async_sessionmaker[AsyncSession],
        trace_storage: TraceStorage,
        runtime_hub: RuntimeHub,
    ):
        self.session_maker = session_maker
        self.trace_storage = trace_storage
        self.runtime_hub = runtime_hub

    async def run(self, session_id: UUID) -> None:
        async with self.session_maker() as db:
            session_row = await db.get(SessionModel, session_id)
            if session_row is None:
                return

            session_row.status = SessionStatus.running
            session_row.started_at = datetime.now(timezone.utc)
            await db.commit()
            await db.refresh(session_row)

            rules_result = await db.execute(select(AnomalyRuleModel).where(AnomalyRuleModel.enabled.is_(True)))
            rules = list(rules_result.scalars().all())

        metadata = dict(session_row.metadata_json or {})
        adapter_config = dict(session_row.adapter_config_json or {})
        runtime = await self.runtime_hub.hydrate_control(session_id, dict(session_row.control_json or {}))

        anomaly_engine = AnomalyEngine.from_db_rows(rules, model_name=session_row.model_name)

        start_event = {
            "version": "1.0",
            "event_type": "session_status",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "payload": {"status": "running", "session_id": str(session_id)},
        }
        emitted = self._emit(runtime, session_id, start_event)
        await self._set_last_event_index(session_id, emitted.get("event_index", -1))

        try:
            adapter = create_adapter(session_row.adapter, session_row.model_name, {**metadata, **adapter_config})

            if not runtime.pause_gate.is_set():
                await self._set_session_status(session_id, SessionStatus.paused)

            async for emission in adapter.stream(prompt=session_row.prompt, max_tokens=session_row.max_tokens):
                if runtime.stop_requested:
                    await self._finalize_canceled(session_id, runtime)
                    return

                await runtime.wait_until_resumed()

                stream_latency_ms.observe(emission.latency_ms)
                token_event = {
                    "version": "1.0",
                    "event_type": "token_step",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "payload": {
                        "token_index": emission.token_index,
                        "token_text": emission.token_text,
                        "token_id": emission.token_id,
                        "logprob": round(emission.logprob, 6),
                        "latency_ms": round(emission.latency_ms, 3),
                    },
                }
                token_emitted = self._emit(runtime, session_id, token_event)
                await self._set_progress(session_id, emission.token_index, token_emitted.get("event_index", -1))

                attentions = emission.attentions
                if session_row.capture_mode == "sampled":
                    max_frames = int(metadata.get("max_attention_frames", 96))
                    stride = max(1, math.ceil(len(attentions) / max_frames))
                    attentions = attentions[::stride]

                for attention in attentions:
                    entropy = compute_entropy(attention.weights)
                    frame_event = {
                        "version": "1.0",
                        "event_type": "attention_frame",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "payload": {
                            "token_index": emission.token_index,
                            "layer": attention.layer,
                            "head": attention.head,
                            "source_span": {"start": 0, "end": max(0, len(attention.weights) - 1)},
                            "target_span": {"start": emission.token_index, "end": emission.token_index},
                            "weights": sparse_compress(attention.weights),
                            "entropy": round(entropy, 6),
                        },
                    }
                    emitted = self._emit(runtime, session_id, frame_event)
                    await self._set_last_event_index(session_id, emitted.get("event_index", -1))

                    anomalies = anomaly_engine.evaluate(
                        token_index=emission.token_index,
                        layer=attention.layer,
                        head=attention.head,
                        weights=attention.weights,
                        entropy=entropy,
                    )
                    for anomaly in anomalies:
                        anomaly_event = {
                            "version": "1.0",
                            "event_type": "anomaly_event",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "payload": anomaly,
                        }
                        anomaly_emitted = self._emit(runtime, session_id, anomaly_event)
                        await self._set_last_event_index(session_id, anomaly_emitted.get("event_index", -1))
                        await self._persist_anomaly(db_payload=anomaly, session_id=session_id, event_index=anomaly_emitted["event_index"])

                        if runtime.should_break_on_anomaly(anomaly["type"]):
                            await self._pause_for_breakpoint(
                                session_id=session_id,
                                runtime=runtime,
                                reason=f"anomaly:{anomaly['type']}",
                                token_index=emission.token_index,
                            )

                if runtime.should_break_on_token(emission.token_index):
                    await self._pause_for_breakpoint(
                        session_id=session_id,
                        runtime=runtime,
                        reason="token_breakpoint",
                        token_index=emission.token_index,
                    )

            parquet_path = self.trace_storage.finalize_to_parquet(session_id)
            await self._set_session_status(
                session_id=session_id,
                status=SessionStatus.completed,
                trace_jsonl=str(self.trace_storage.trace_jsonl_path(session_id)),
                trace_parquet=parquet_path,
                error_message=None,
            )
            session_completed_total.labels(status="completed").inc()
            await self.runtime_hub.mark_finished(session_id, "completed")
        except Exception as exc:
            await self._set_session_status(
                session_id=session_id,
                status=SessionStatus.failed,
                trace_jsonl=str(self.trace_storage.trace_jsonl_path(session_id)),
                trace_parquet=self._existing_parquet(session_id),
                error_message=str(exc),
            )
            session_completed_total.labels(status="failed").inc()
            await self.runtime_hub.mark_finished(session_id, "failed", str(exc))

    async def _pause_for_breakpoint(self, session_id: UUID, runtime: SessionRuntime, reason: str, token_index: int) -> None:
        runtime.set_paused(True)
        await self._patch_control(session_id, paused=True)
        await self._set_session_status(session_id, SessionStatus.paused)
        self._emit(
            runtime,
            session_id,
            {
                "version": "1.0",
                "event_type": "session_status",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "payload": {
                    "status": "paused",
                    "reason": reason,
                    "token_index": token_index,
                },
            },
        )
        await runtime.wait_until_resumed()
        await self._patch_control(session_id, paused=False)
        await self._set_session_status(session_id, SessionStatus.running)

    async def _finalize_canceled(self, session_id: UUID, runtime: SessionRuntime) -> None:
        parquet_path = self.trace_storage.finalize_to_parquet(session_id)
        await self._set_session_status(
            session_id=session_id,
            status=SessionStatus.canceled,
            trace_jsonl=str(self.trace_storage.trace_jsonl_path(session_id)),
            trace_parquet=parquet_path,
            error_message="stopped_by_control",
        )
        session_completed_total.labels(status="canceled").inc()
        await self.runtime_hub.mark_finished(session_id, "canceled", "stopped_by_control")

    def _existing_parquet(self, session_id: UUID) -> str | None:
        path = self.trace_storage.trace_parquet_path(session_id)
        return str(path) if path.exists() else None

    def _emit(self, runtime: SessionRuntime, session_id: UUID, event: dict[str, Any]) -> dict[str, Any]:
        emitted = runtime.publish(event)
        self.trace_storage.append_event(session_id, emitted)
        events_emitted_total.labels(event_type=event["event_type"]).inc()
        return emitted

    async def _persist_anomaly(self, db_payload: dict[str, Any], session_id: UUID, event_index: int) -> None:
        async with self.session_maker() as db:
            row = AnomalyEventModel(
                session_id=session_id,
                event_index=event_index,
                type=RuleType(db_payload["type"]),
                severity=db_payload["severity"],
                confidence=float(db_payload["confidence"]),
                evidence=db_payload["evidence"],
            )
            db.add(row)
            await db.commit()

    async def _set_progress(self, session_id: UUID, token_index: int, event_index: int) -> None:
        async with self.session_maker() as db:
            row = await db.get(SessionModel, session_id)
            if row is None:
                return
            row.current_token_index = token_index
            row.last_event_index = event_index
            await db.commit()

    async def _set_last_event_index(self, session_id: UUID, event_index: int) -> None:
        async with self.session_maker() as db:
            row = await db.get(SessionModel, session_id)
            if row is None:
                return
            row.last_event_index = event_index
            await db.commit()

    async def _patch_control(self, session_id: UUID, **changes) -> None:
        async with self.session_maker() as db:
            row = await db.get(SessionModel, session_id)
            if row is None:
                return
            current = dict(row.control_json or {})
            current.update(changes)
            row.control_json = current
            await db.commit()

    async def _set_session_status(
        self,
        session_id: UUID,
        status: SessionStatus,
        trace_jsonl: str | None = None,
        trace_parquet: str | None = None,
        error_message: str | None = None,
    ) -> None:
        async with self.session_maker() as db:
            row = await db.get(SessionModel, session_id)
            if row is None:
                return
            row.status = status
            if trace_jsonl is not None:
                row.trace_jsonl_path = trace_jsonl
            if trace_parquet is not None:
                row.trace_parquet_path = trace_parquet
            row.error_message = error_message
            if status in {SessionStatus.completed, SessionStatus.failed, SessionStatus.canceled}:
                row.completed_at = datetime.now(timezone.utc)
            await db.commit()
