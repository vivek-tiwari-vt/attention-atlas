from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator


@dataclass
class AttentionSlice:
    layer: int
    head: int
    weights: list[float]


@dataclass
class TokenEmission:
    token_index: int
    token_text: str
    logprob: float
    latency_ms: float
    attentions: list[AttentionSlice]
    token_id: int | None = None


class AdapterError(RuntimeError):
    pass


class BaseAttentionAdapter(ABC):
    def __init__(self, model_name: str, config: dict):
        self.model_name = model_name
        self.config = config

    @abstractmethod
    async def stream(self, prompt: str, max_tokens: int) -> AsyncIterator[TokenEmission]:
        raise NotImplementedError
