from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator, Any

from attention_atlas.services.adapters.base import AdapterError, BaseAttentionAdapter, TokenEmission
from attention_atlas.services.adapters.utils import extract_attention_slices


class VllmAttentionAdapter(BaseAttentionAdapter):
    def __init__(self, model_name: str, config: dict):
        super().__init__(model_name, config)
        try:
            from vllm import LLM, SamplingParams  # type: ignore
        except ImportError as exc:
            raise AdapterError("vLLM adapter requires `vllm` package") from exc

        trust_remote_code = bool(config.get("trust_remote_code", False))
        tensor_parallel_size = int(config.get("tensor_parallel_size", 1))
        dtype = config.get("dtype", "auto")

        self._llm = LLM(
            model=model_name,
            trust_remote_code=trust_remote_code,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            enforce_eager=bool(config.get("enforce_eager", True)),
        )
        self._SamplingParams = SamplingParams
        self._attention_backend = config.get("attention_backend", "transformers-sidecar")
        self._sidecar = None

        if self._attention_backend in {"transformers-sidecar", "auto"}:
            self._sidecar = self._init_sidecar(model_name, trust_remote_code)

    def _init_sidecar(self, model_name: str, trust_remote_code: bool):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
            import torch
        except ImportError:
            return None

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        model.eval()
        model.to(self.config.get("device", "cpu"))
        return {"tokenizer": tokenizer, "model": model, "torch": torch}

    def _extract_native_attentions(self, output: Any) -> list:
        candidate = getattr(output, "attentions", None)
        if candidate is None and isinstance(output, dict):
            candidate = output.get("attentions")
        if candidate is None:
            return []
        return extract_attention_slices(candidate)

    def _extract_sidecar_attentions(self, prompt_with_generation: str) -> list:
        if self._sidecar is None:
            return []
        tokenizer = self._sidecar["tokenizer"]
        model = self._sidecar["model"]
        torch = self._sidecar["torch"]
        device = self.config.get("device", "cpu")

        encoded = tokenizer(prompt_with_generation, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = model(**encoded, output_attentions=True, use_cache=False)
        return extract_attention_slices(outputs.attentions)

    @staticmethod
    def _extract_first_output(result: Any) -> Any:
        # vLLM returns list[RequestOutput]
        first = result[0] if isinstance(result, list) and result else result
        if first is None:
            return None
        outputs = getattr(first, "outputs", None)
        if isinstance(outputs, list) and outputs:
            return outputs[0]
        return first

    @staticmethod
    def _extract_token_and_logprob(output: Any) -> tuple[int | None, str, float]:
        token_id = None
        token_text = ""
        logprob = -10.0

        token_ids = getattr(output, "token_ids", None)
        if isinstance(token_ids, list) and token_ids:
            token_id = int(token_ids[-1])

        text = getattr(output, "text", None)
        if isinstance(text, str):
            token_text = text

        logprobs = getattr(output, "logprobs", None)
        if isinstance(logprobs, list) and logprobs:
            latest = logprobs[-1]
            if isinstance(latest, dict) and token_id is not None and token_id in latest:
                try:
                    logprob = float(latest[token_id])
                except Exception:
                    pass

        return token_id, token_text, logprob

    async def stream(self, prompt: str, max_tokens: int) -> AsyncIterator[TokenEmission]:
        generated_text = ""

        for token_index in range(max_tokens):
            sampling_params = self._SamplingParams(max_tokens=1, temperature=0.0, logprobs=1)
            start = time.perf_counter()
            result = self._llm.generate([prompt + generated_text], sampling_params, use_tqdm=False)
            latency_ms = (time.perf_counter() - start) * 1000

            first_output = self._extract_first_output(result)
            if first_output is None:
                break

            token_id, token_text, logprob = self._extract_token_and_logprob(first_output)
            if token_text == "":
                break

            attentions = self._extract_native_attentions(first_output)
            if not attentions:
                attentions = self._extract_sidecar_attentions(prompt + generated_text + token_text)

            if not attentions:
                raise AdapterError(
                    "vLLM generation succeeded, but no attention tensors were available. "
                    "Enable transformers sidecar dependencies or native attention support in your vLLM build."
                )

            yield TokenEmission(
                token_index=token_index,
                token_text=token_text,
                logprob=float(logprob),
                latency_ms=latency_ms,
                attentions=attentions,
                token_id=token_id,
            )

            generated_text += token_text
            await asyncio.sleep(0)
