from __future__ import annotations

import asyncio
import random
import time
from typing import AsyncIterator

from attention_atlas.services.adapters.base import AttentionSlice, BaseAttentionAdapter, TokenEmission


class MockAttentionAdapter(BaseAttentionAdapter):
    async def stream(self, prompt: str, max_tokens: int) -> AsyncIterator[TokenEmission]:
        random.seed(self.config.get("seed", 42))
        context = prompt.strip().split()
        base_vocab = [
            "analyzes",
            "focuses",
            "observes",
            "context",
            "reasoning",
            "layer",
            "signal",
            "token",
            "aligns",
            "evidence",
        ]

        num_layers = int(self.config.get("num_layers", 8))
        num_heads = int(self.config.get("num_heads", 8))

        for token_index in range(max_tokens):
            token = base_vocab[token_index % len(base_vocab)]
            logprob = -random.random() * 2

            start = time.perf_counter()
            await asyncio.sleep(float(self.config.get("latency_s", 0.02)))
            latency_ms = (time.perf_counter() - start) * 1000

            source_len = max(1, len(context) + token_index)
            attentions: list[AttentionSlice] = []
            for layer in range(num_layers):
                for head in range(num_heads):
                    raw = [random.random() for _ in range(source_len)]
                    total = sum(raw)
                    weights = [w / total for w in raw]
                    attentions.append(AttentionSlice(layer=layer, head=head, weights=weights))

            yield TokenEmission(
                token_index=token_index,
                token_text=token,
                logprob=logprob,
                latency_ms=latency_ms,
                attentions=attentions,
                token_id=None,
            )
