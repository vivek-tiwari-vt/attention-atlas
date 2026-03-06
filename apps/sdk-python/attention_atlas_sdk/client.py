from __future__ import annotations

from typing import Any

import httpx


class AttentionAtlasClient:
    def __init__(self, base_url: str = "http://localhost:8000/v1", timeout: float = 30.0):
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def create_session(
        self,
        model: str,
        prompt: str,
        adapter: str = "mock",
        capture_mode: str = "sampled",
        max_tokens: int = 64,
        adapter_config: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        resp = self._client.post(
            "/sessions",
            json={
                "model": model,
                "prompt": prompt,
                "adapter": adapter,
                "capture_mode": capture_mode,
                "max_tokens": max_tokens,
                "adapter_config": adapter_config or {},
                "metadata": metadata or {},
            },
        )
        resp.raise_for_status()
        return resp.json()

    def get_session(self, session_id: str) -> dict[str, Any]:
        resp = self._client.get(f"/sessions/{session_id}")
        resp.raise_for_status()
        return resp.json()

    def control_session(self, session_id: str, action: str, token_indices: list[int] | None = None, anomaly_types: list[str] | None = None) -> dict[str, Any]:
        resp = self._client.post(
            f"/sessions/{session_id}/control",
            json={"action": action, "token_indices": token_indices or [], "anomaly_types": anomaly_types or []},
        )
        resp.raise_for_status()
        return resp.json()

    def get_replay(
        self,
        session_id: str,
        page: int = 1,
        page_size: int = 200,
        from_event_index: int | None = None,
        to_event_index: int | None = None,
        event_type: str | None = None,
    ) -> dict[str, Any]:
        params = {"page": page, "page_size": page_size}
        if from_event_index is not None:
            params["from_event_index"] = from_event_index
        if to_event_index is not None:
            params["to_event_index"] = to_event_index
        if event_type is not None:
            params["event_type"] = event_type

        resp = self._client.get(f"/sessions/{session_id}/replay", params=params)
        resp.raise_for_status()
        return resp.json()

    def get_anomalies(self, session_id: str) -> list[dict[str, Any]]:
        resp = self._client.get(f"/sessions/{session_id}/anomalies")
        resp.raise_for_status()
        return resp.json()

    def create_anomaly_rule(self, name: str, rule_type: str, thresholds: dict[str, float], severity: str = "medium") -> dict[str, Any]:
        resp = self._client.post(
            "/anomaly-rules",
            json={"name": name, "type": rule_type, "severity": severity, "thresholds": thresholds, "enabled": True},
        )
        resp.raise_for_status()
        return resp.json()

    def export_session(self, session_id: str) -> bytes:
        resp = self._client.get(f"/sessions/{session_id}/export")
        resp.raise_for_status()
        return resp.content

    def import_session(self, bundle: bytes) -> dict[str, Any]:
        resp = self._client.post("/sessions/import", content=bundle, headers={"Content-Type": "application/gzip"})
        resp.raise_for_status()
        return resp.json()
