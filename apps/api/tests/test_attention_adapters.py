import json
import sys
import types
from pathlib import Path

import pytest

from attention_atlas.services.adapters.base import TokenEmission
from attention_atlas.services.adapters.utils import extract_attention_slices
from attention_atlas.services.adapters.vllm_adapter import VllmAttentionAdapter


FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    "name, expected_layers, expected_heads",
    [
        ("attention_mha.json", {0, 1}, {0, 1}),
        ("attention_gqa.json", {0}, {0, 1, 2, 3}),
        ("attention_mqa.json", {0}, {0}),
    ],
)
def test_extract_attention_slices_from_golden_fixtures(name, expected_layers, expected_heads):
    payload = json.loads((FIXTURE_DIR / name).read_text())
    slices = extract_attention_slices(payload["attentions"])

    assert slices
    assert {item.layer for item in slices} == expected_layers
    assert {item.head for item in slices} == expected_heads
    assert all(len(item.weights) > 0 for item in slices)


def test_extract_attention_slices_with_collapsed_heads_shape():
    attentions = [
        [
            [
                [0.2, 0.8],
                [0.3, 0.7],
            ]
        ]
    ]
    slices = extract_attention_slices(attentions)
    assert len(slices) == 1
    assert slices[0].layer == 0
    assert slices[0].head == 0
    assert slices[0].weights == [0.3, 0.7]


@pytest.mark.asyncio
async def test_vllm_adapter_streams_with_native_attentions(monkeypatch):
    class FakeSamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeGeneration:
        def __init__(self, text, token_id, logprob):
            self.text = text
            self.token_ids = [token_id]
            self.logprobs = [{token_id: logprob}]
            self.attentions = [
                [
                    [
                        [[0.2, 0.8], [0.3, 0.7]],
                        [[0.1, 0.9], [0.4, 0.6]],
                    ]
                ]
            ]

    class FakeRequestOutput:
        def __init__(self, text, token_id, logprob):
            self.outputs = [FakeGeneration(text, token_id, logprob)]

    class FakeLLM:
        def __init__(self, **kwargs):
            self.calls = 0

        def generate(self, prompts, sampling_params, use_tqdm=False):
            self.calls += 1
            token_id = 100 + self.calls
            text = f"t{self.calls}"
            return [FakeRequestOutput(text, token_id, -0.1 * self.calls)]

    fake_vllm = types.SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeSamplingParams)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    adapter = VllmAttentionAdapter("fake-model", {"attention_backend": "native"})

    events: list[TokenEmission] = []
    async for emission in adapter.stream("hello", max_tokens=2):
        events.append(emission)

    assert len(events) == 2
    assert events[0].token_text == "t1"
    assert events[1].token_id == 102
    assert len(events[0].attentions) == 2
