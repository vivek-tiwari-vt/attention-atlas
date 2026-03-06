from __future__ import annotations

import io
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import orjson
import pyarrow as pa
import pyarrow.parquet as pq


class TraceStorage:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def trace_jsonl_path(self, session_id: UUID) -> Path:
        return self.root / f"{session_id}.jsonl"

    def trace_parquet_path(self, session_id: UUID) -> Path:
        return self.root / f"{session_id}.parquet"

    def append_event(self, session_id: UUID, event: dict[str, Any]) -> None:
        path = self.trace_jsonl_path(session_id)
        data = orjson.dumps(event)
        with path.open("ab") as f:
            f.write(data + b"\n")

    def finalize_to_parquet(self, session_id: UUID) -> str | None:
        jsonl_path = self.trace_jsonl_path(session_id)
        if not jsonl_path.exists():
            return None

        rows: list[dict[str, Any]] = []
        with jsonl_path.open("rb") as f:
            for line in f:
                if line.strip():
                    rows.append(orjson.loads(line))

        if not rows:
            return None

        table = pa.Table.from_pylist(rows)
        parquet_path = self.trace_parquet_path(session_id)
        pq.write_table(table, parquet_path, compression="zstd")
        return str(parquet_path)

    def read_replay(self, session_id: UUID, page: int, page_size: int) -> tuple[int, list[dict[str, Any]]]:
        rows = self.read_all_events(session_id)
        total = len(rows)
        start = max(0, (page - 1) * page_size)
        end = start + page_size
        return total, rows[start:end]

    def read_all_events(self, session_id: UUID) -> list[dict[str, Any]]:
        parquet_path = self.trace_parquet_path(session_id)
        if parquet_path.exists():
            table = pq.read_table(parquet_path)
            return table.to_pylist()

        jsonl_path = self.trace_jsonl_path(session_id)
        rows: list[dict[str, Any]] = []
        if jsonl_path.exists():
            with jsonl_path.open("rb") as f:
                for line in f:
                    if line.strip():
                        rows.append(orjson.loads(line))
        return rows

    def delete_session_traces(self, session_id: UUID) -> int:
        deleted = 0
        for path in (self.trace_jsonl_path(session_id), self.trace_parquet_path(session_id)):
            if path.exists():
                path.unlink()
                deleted += 1
        return deleted

    def cleanup_orphan_traces(self, keep_session_ids: set[UUID], older_than_days: int = 14) -> int:
        deleted = 0
        cutoff = datetime.now(timezone.utc).timestamp() - (older_than_days * 86400)
        for path in self.root.glob("*.*"):
            if path.suffix not in {".jsonl", ".parquet"}:
                continue
            session_id_text = path.stem
            try:
                session_id = UUID(session_id_text)
            except ValueError:
                continue

            if session_id in keep_session_ids:
                continue

            stat = path.stat()
            if stat.st_mtime <= cutoff:
                path.unlink()
                deleted += 1
        return deleted

    def export_bundle(
        self,
        session_payload: dict[str, Any],
        anomalies: list[dict[str, Any]],
        events: list[dict[str, Any]],
        session_id: UUID,
    ) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            session_bytes = orjson.dumps(session_payload)
            session_info = tarfile.TarInfo(name="session.json")
            session_info.size = len(session_bytes)
            tar.addfile(session_info, io.BytesIO(session_bytes))

            anomalies_bytes = b"\n".join(orjson.dumps(item) for item in anomalies)
            anomalies_info = tarfile.TarInfo(name="anomalies.jsonl")
            anomalies_info.size = len(anomalies_bytes)
            tar.addfile(anomalies_info, io.BytesIO(anomalies_bytes))

            events_bytes = b"\n".join(orjson.dumps(item) for item in events)
            events_info = tarfile.TarInfo(name="events.jsonl")
            events_info.size = len(events_bytes)
            tar.addfile(events_info, io.BytesIO(events_bytes))

            parquet_path = self.trace_parquet_path(session_id)
            if parquet_path.exists():
                tar.add(parquet_path, arcname="trace.parquet")

        return buf.getvalue()

    def import_bundle(self, bundle_bytes: bytes, session_id: UUID) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        session_payload: dict[str, Any] = {}
        anomalies: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []

        with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode="r:gz") as tar:
            session_member = tar.extractfile("session.json")
            if session_member is None:
                raise ValueError("bundle_missing_session_json")
            session_payload = orjson.loads(session_member.read())

            anomalies_member = tar.extractfile("anomalies.jsonl")
            if anomalies_member is not None:
                for line in anomalies_member.read().splitlines():
                    if line.strip():
                        anomalies.append(orjson.loads(line))

            events_member = tar.extractfile("events.jsonl")
            if events_member is not None:
                for line in events_member.read().splitlines():
                    if line.strip():
                        events.append(orjson.loads(line))

            parquet_member = tar.extractfile("trace.parquet")
            if parquet_member is not None:
                parquet_bytes = parquet_member.read()
                self.trace_parquet_path(session_id).write_bytes(parquet_bytes)

        if events:
            with self.trace_jsonl_path(session_id).open("wb") as f:
                for event in events:
                    f.write(orjson.dumps(event) + b"\n")

            if not self.trace_parquet_path(session_id).exists():
                self.finalize_to_parquet(session_id)

        return session_payload, anomalies, events
