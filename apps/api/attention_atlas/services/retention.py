from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from attention_atlas.models import SessionModel, SessionStatus
from attention_atlas.services.storage import TraceStorage


class RetentionService:
    def __init__(self, session_maker: async_sessionmaker[AsyncSession], trace_storage: TraceStorage, retention_days: int):
        self.session_maker = session_maker
        self.trace_storage = trace_storage
        self.retention_days = retention_days

    async def run(self) -> tuple[int, int]:
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.retention_days)
        statuses = {SessionStatus.completed, SessionStatus.failed, SessionStatus.canceled}

        deleted_sessions = 0
        deleted_traces = 0

        async with self.session_maker() as db:
            result = await db.execute(select(SessionModel))
            rows = list(result.scalars().all())

            keep_ids = {row.id for row in rows}
            for row in rows:
                completed_at = _to_aware(row.completed_at)
                expires_at = _to_aware(row.expires_at)

                expired_by_date = completed_at is not None and completed_at < cutoff
                expired_by_explicit = expires_at is not None and expires_at < datetime.now(timezone.utc)
                if row.status in statuses and (expired_by_date or expired_by_explicit):
                    deleted_traces += self.trace_storage.delete_session_traces(row.id)
                    await db.delete(row)
                    deleted_sessions += 1
                    keep_ids.discard(row.id)

            await db.commit()

        deleted_traces += self.trace_storage.cleanup_orphan_traces(keep_session_ids=keep_ids, older_than_days=self.retention_days)
        return deleted_sessions, deleted_traces


def _to_aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value
