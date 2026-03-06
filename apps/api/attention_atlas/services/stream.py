from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import UUID


@dataclass
class SessionRuntime:
    session_id: UUID
    subscribers: dict[int, asyncio.Queue] = field(default_factory=dict)
    recent_events: deque = field(default_factory=lambda: deque(maxlen=10000))
    next_event_index: int = 0
    next_subscriber_id: int = 0
    finished: bool = False
    stop_requested: bool = False
    pause_gate: asyncio.Event = field(default_factory=asyncio.Event)
    breakpoints_token_indices: set[int] = field(default_factory=set)
    break_on_anomaly_types: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.pause_gate.set()

    def register(self, maxsize: int = 512) -> tuple[int, asyncio.Queue]:
        sub_id = self.next_subscriber_id
        self.next_subscriber_id += 1
        queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self.subscribers[sub_id] = queue
        for event in self.recent_events:
            if queue.full():
                break
            queue.put_nowait(event)
        return sub_id, queue

    def unregister(self, sub_id: int) -> None:
        self.subscribers.pop(sub_id, None)

    def publish(self, event: dict) -> dict:
        event = {**event, "event_index": self.next_event_index}
        self.next_event_index += 1
        self.recent_events.append(event)

        for queue in self.subscribers.values():
            if queue.full() and event.get("event_type") == "attention_frame":
                continue
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
        return event

    def set_paused(self, paused: bool) -> None:
        if paused:
            self.pause_gate.clear()
        else:
            self.pause_gate.set()

    async def wait_until_resumed(self) -> None:
        await self.pause_gate.wait()

    def set_breakpoints(self, token_indices: list[int], anomaly_types: list[str]) -> None:
        self.breakpoints_token_indices = {int(idx) for idx in token_indices if int(idx) >= 0}
        self.break_on_anomaly_types = {item for item in anomaly_types}

    def clear_breakpoints(self) -> None:
        self.breakpoints_token_indices.clear()
        self.break_on_anomaly_types.clear()

    def should_break_on_token(self, token_index: int) -> bool:
        return token_index in self.breakpoints_token_indices

    def should_break_on_anomaly(self, anomaly_type: str) -> bool:
        return anomaly_type in self.break_on_anomaly_types


class RuntimeHub:
    def __init__(self):
        self._runtimes: dict[UUID, SessionRuntime] = {}
        self._lock = asyncio.Lock()

    async def get_or_create(self, session_id: UUID) -> SessionRuntime:
        async with self._lock:
            runtime = self._runtimes.get(session_id)
            if runtime is None:
                runtime = SessionRuntime(session_id=session_id)
                self._runtimes[session_id] = runtime
            return runtime

    async def hydrate_control(self, session_id: UUID, control: dict) -> SessionRuntime:
        runtime = await self.get_or_create(session_id)
        runtime.set_paused(bool(control.get("paused", False)))
        runtime.stop_requested = bool(control.get("stop_requested", False))
        runtime.set_breakpoints(control.get("breakpoints_token_indices", []), control.get("break_on_anomaly_types", []))
        return runtime

    async def get(self, session_id: UUID) -> SessionRuntime | None:
        async with self._lock:
            return self._runtimes.get(session_id)

    async def pause(self, session_id: UUID) -> SessionRuntime:
        runtime = await self.get_or_create(session_id)
        runtime.set_paused(True)
        return runtime

    async def resume(self, session_id: UUID) -> SessionRuntime:
        runtime = await self.get_or_create(session_id)
        runtime.set_paused(False)
        return runtime

    async def stop(self, session_id: UUID) -> SessionRuntime:
        runtime = await self.get_or_create(session_id)
        runtime.stop_requested = True
        runtime.set_paused(False)
        return runtime

    async def set_breakpoints(self, session_id: UUID, token_indices: list[int], anomaly_types: list[str]) -> SessionRuntime:
        runtime = await self.get_or_create(session_id)
        runtime.set_breakpoints(token_indices=token_indices, anomaly_types=anomaly_types)
        return runtime

    async def clear_breakpoints(self, session_id: UUID) -> SessionRuntime:
        runtime = await self.get_or_create(session_id)
        runtime.clear_breakpoints()
        return runtime

    async def mark_finished(self, session_id: UUID, status: str, message: str | None = None) -> None:
        runtime = await self.get_or_create(session_id)
        runtime.finished = True
        runtime.set_paused(False)
        runtime.publish(
            {
                "version": "1.0",
                "event_type": "session_status",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "payload": {"status": status, "message": message},
            }
        )

    async def close(self, session_id: UUID) -> None:
        async with self._lock:
            runtime = self._runtimes.get(session_id)
            if runtime is not None and runtime.finished and not runtime.subscribers:
                self._runtimes.pop(session_id, None)
