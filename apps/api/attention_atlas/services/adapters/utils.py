from __future__ import annotations

from typing import Any

from attention_atlas.services.adapters.base import AttentionSlice


def _to_python(data: Any) -> Any:
    if hasattr(data, "detach"):
        data = data.detach()
    if hasattr(data, "cpu"):
        data = data.cpu()
    if hasattr(data, "tolist"):
        data = data.tolist()
    return data


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float))


def _dims(data: Any) -> int:
    dim = 0
    cur = data
    while isinstance(cur, list):
        dim += 1
        if not cur:
            break
        cur = cur[0]
    return dim


def _extract_head_weights(head_data: list) -> list[float]:
    if not head_data:
        return []
    if isinstance(head_data[0], list):
        return [float(v) for v in head_data[-1]]
    return [float(v) for v in head_data]


def extract_attention_slices(attentions: Any) -> list[AttentionSlice]:
    """
    Normalizes attention outputs from transformer variants.

    Supported shapes per layer (after conversion to python lists):
    - [batch, heads, tgt, src]  (typical MHA/GQA)
    - [heads, tgt, src]
    - [heads, src]              (collapsed tgt dimension)
    """

    raw = _to_python(attentions)
    if raw is None:
        return []
    if isinstance(raw, dict):
        raw = raw.get("attentions") or raw.get("attention") or raw.get("attn_weights")
    if raw is None:
        return []

    if not isinstance(raw, (list, tuple)):
        return []

    slices: list[AttentionSlice] = []
    for layer_idx, layer in enumerate(raw):
        layer_data = _to_python(layer)
        if layer_data is None:
            continue
        if not isinstance(layer_data, list) or not layer_data:
            continue

        dims = _dims(layer_data)
        # unwrap batch dimension when present
        if dims >= 4:
            layer_data = layer_data[0]
            dims -= 1

        if dims == 3:
            for head_idx, head_data in enumerate(layer_data):
                if not isinstance(head_data, list):
                    continue
                weights = _extract_head_weights(head_data)
                if weights:
                    slices.append(AttentionSlice(layer=layer_idx, head=head_idx, weights=weights))
        elif dims == 2:
            for head_idx, head_data in enumerate(layer_data):
                if not isinstance(head_data, list):
                    continue
                if head_data and _is_num(head_data[0]):
                    weights = [float(v) for v in head_data]
                else:
                    weights = _extract_head_weights(head_data)
                if weights:
                    slices.append(AttentionSlice(layer=layer_idx, head=head_idx, weights=weights))

    return slices
