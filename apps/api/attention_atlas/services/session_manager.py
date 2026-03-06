from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from attention_atlas.models import SessionModel, SessionStatus
from attention_atlas.services.session_runner import SessionRunner
from attention_atlas.services.stream import RuntimeHub


class SessionManager:
    def __init__(
        self,
        runner: SessionRunner,
        runtime_hub: RuntimeHub,
        session_maker: async_sessionmaker[AsyncSession],
    ):
        self.runner = runner
        self.runtime_hub = runtime_hub
        self.session_maker = session_maker
        self.tasks: dict[UUID, asyncio.Task] = {}
        self._lock = asyncio.Lock()

    async def start(self, session_id: UUID) -> None:
        async with self._lock:
            existing = self.tasks.get(session_id)
            if existing and not existing.done():
                return

            task = asyncio.create_task(self.runner.run(session_id))
            self.tasks[session_id] = task

            def _cleanup(_: asyncio.Task) -> None:
                self.tasks.pop(session_id, None)

            task.add_done_callback(_cleanup)

    async def pause(self, session_id: UUID) -> None:
        runtime = await self.runtime_hub.pause(session_id)
        runtime.publish(
            {
                "version": "1.0",
                "event_type": "control_state",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "payload": {"paused": True},
            }
        )
        await self._patch_control(session_id, paused=True)
        await self._set_status_if_running(session_id, SessionStatus.paused)

    async def resume(self, session_id: UUID) -> None:
        runtime = await self.runtime_hub.resume(session_id)
        runtime.publish(
            {
                "version": "1.0",
                "event_type": "control_state",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "payload": {"paused": False},
            }
        )
        await self._patch_control(session_id, paused=False)
        await self._set_status_if_running(session_id, SessionStatus.running)

    async def stop(self, session_id: UUID) -> None:
        runtime = await self.runtime_hub.stop(session_id)
        runtime.publish(
            {
                "version": "1.0",
                "event_type": "control_state",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "payload": {"stop_requested": True},
            }
        )
        await self._patch_control(session_id, stop_requested=True)

    async def set_breakpoints(self, session_id: UUID, token_indices: list[int], anomaly_types: list[str]) -> None:
        runtime = await self.runtime_hub.set_breakpoints(session_id, token_indices, anomaly_types)
        runtime.publish(
            {
                "version": "1.0",
                "event_type": "control_state",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "payload": {
                    "breakpoints_token_indices": sorted(runtime.breakpoints_token_indices),
                    "break_on_anomaly_types": sorted(runtime.break_on_anomaly_types),
                },
            }
        )
        await self._patch_control(
            session_id,
            breakpoints_token_indices=sorted(runtime.breakpoints_token_indices),
            break_on_anomaly_types=sorted(runtime.break_on_anomaly_types),
        )

    async def clear_breakpoints(self, session_id: UUID) -> None:
        runtime = await self.runtime_hub.clear_breakpoints(session_id)
        runtime.publish(
            {
                "version": "1.0",
                "event_type": "control_state",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "payload": {
                    "breakpoints_token_indices": [],
                    "break_on_anomaly_types": [],
                },
            }
        )
        await self._patch_control(session_id, breakpoints_token_indices=[], break_on_anomaly_types=[])

    async def recover_interrupted_sessions(self) -> int:
        """
        Guarantees metadata consistency after restart:
        any in-flight session is marked failed_interrupted while retaining partial traces.
        """
        interrupted_statuses = {SessionStatus.pending, SessionStatus.running, SessionStatus.paused}
        recovered = 0
        async with self.session_maker() as db:
            result = await db.execute(select(SessionModel).where(SessionModel.status.in_(interrupted_statuses)))
            rows = list(result.scalars().all())
            for row in rows:
                row.status = SessionStatus.failed
                if not row.error_message:
                    row.error_message = "interrupted_by_restart_partial_replay_available"
                row.completed_at = datetime.now(timezone.utc)
                recovered += 1
            await db.commit()
        return recovered

    async def _patch_control(self, session_id: UUID, **changes) -> None:
        async with self.session_maker() as db:
            row = await db.get(SessionModel, session_id)
            if row is None:
                return
            current = dict(row.control_json or {})
            current.update(changes)
            row.control_json = current
            await db.commit()

    async def _set_status_if_running(self, session_id: UUID, status: SessionStatus) -> None:
        async with self.session_maker() as db:
            row = await db.get(SessionModel, session_id)
            if row is None:
                return
            if row.status in {SessionStatus.running, SessionStatus.paused}:
                row.status = status
                await db.commit()
