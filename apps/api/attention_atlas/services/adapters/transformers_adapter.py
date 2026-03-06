from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator

from attention_atlas.services.adapters.base import AdapterError, BaseAttentionAdapter, TokenEmission
from attention_atlas.services.adapters.utils import extract_attention_slices


class TransformersAttentionAdapter(BaseAttentionAdapter):
    def __init__(self, model_name: str, config: dict):
        super().__init__(model_name, config)
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:  # pragma: no cover - runtime dependency
            raise AdapterError("Transformers adapter requires `transformers` package") from exc

        self._torch = self._import_torch()
        trust_remote_code = bool(config.get("trust_remote_code", False))
        torch_dtype = config.get("torch_dtype", None)
        dtype_value = getattr(self._torch, torch_dtype, None) if isinstance(torch_dtype, str) else None

        self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        model_kwargs = {"trust_remote_code": trust_remote_code}
        if dtype_value is not None:
            model_kwargs["torch_dtype"] = dtype_value

        self._model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        self._model.eval()

        self._device = config.get("device", "cpu")
        self._model.to(self._device)

    @staticmethod
    def _import_torch():
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise AdapterError("Transformers adapter requires `torch` package") from exc
        return torch

    async def stream(self, prompt: str, max_tokens: int) -> AsyncIterator[TokenEmission]:
        torch = self._torch
        encoded = self._tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self._device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self._device)

        past_key_values = None
        stop_on_eos = bool(self.config.get("stop_on_eos", True))

        for token_index in range(max_tokens):
            start = time.perf_counter()
            with torch.no_grad():
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=True,
                    past_key_values=past_key_values,
                    output_attentions=True,
                )
            latency_ms = (time.perf_counter() - start) * 1000

            logits = outputs.logits[:, -1, :]
            probs = torch.log_softmax(logits, dim=-1)
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            token_id = int(next_token.item())
            logprob = float(probs[0, token_id].item())
            token_text = self._tokenizer.decode(next_token[0], skip_special_tokens=False)

            attentions = extract_attention_slices(outputs.attentions)

            yield TokenEmission(
                token_index=token_index,
                token_text=token_text,
                logprob=logprob,
                latency_ms=latency_ms,
                attentions=attentions,
                token_id=token_id,
            )

            if stop_on_eos and self._tokenizer.eos_token_id is not None and token_id == self._tokenizer.eos_token_id:
                break

            input_ids = next_token
            attention_mask = None
            past_key_values = outputs.past_key_values
            await asyncio.sleep(0)
