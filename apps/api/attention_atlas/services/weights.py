from __future__ import annotations

import math


def compute_entropy(weights: list[float], eps: float = 1e-12) -> float:
    entropy = 0.0
    for value in weights:
        p = max(value, eps)
        entropy -= p * math.log(p)
    return entropy


def sparse_compress(weights: list[float], top_k: int = 64) -> dict:
    if not weights:
        return {"encoding": "sparse-v1", "shape": [1, 0], "indices": [], "values": []}

    k = min(top_k, len(weights))
    ranked = sorted(enumerate(weights), key=lambda x: x[1], reverse=True)[:k]
    ranked.sort(key=lambda x: x[0])

    indices = [idx for idx, _ in ranked]
    values = [round(val, 8) for _, val in ranked]
    return {
        "encoding": "sparse-v1",
        "shape": [1, len(weights)],
        "indices": indices,
        "values": values,
    }
