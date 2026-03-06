from attention_atlas.services.adapters.base import BaseAttentionAdapter
from attention_atlas.services.adapters.mock import MockAttentionAdapter
from attention_atlas.services.adapters.transformers_adapter import TransformersAttentionAdapter
from attention_atlas.services.adapters.vllm_adapter import VllmAttentionAdapter


def create_adapter(adapter: str, model_name: str, config: dict) -> BaseAttentionAdapter:
    if adapter == "mock":
        return MockAttentionAdapter(model_name=model_name, config=config)
    if adapter == "transformers":
        return TransformersAttentionAdapter(model_name=model_name, config=config)
    if adapter == "vllm":
        return VllmAttentionAdapter(model_name=model_name, config=config)
    raise ValueError(f"Unsupported adapter: {adapter}")
