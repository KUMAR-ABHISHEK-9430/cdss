"""LLM client with Hugging Face (transformers), OpenAI-compatible and mock backends."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from typing import Any

import structlog

from src.config import settings
from src.ingestion.memory_utils import free_memory, resolve_device

logger = structlog.get_logger(__name__)

FALLBACK_TEXT = "Unable to generate response due to inference service unavailability."


class LLMResponse:
    """Standardized response from the LLM client."""

    def __init__(self, text: str, model: str, raw_response: dict | None = None) -> None:
        self.text = text
        self.model = model
        self.raw_response = raw_response or {}


class HFChatModel:
    """Lazy-loaded causal LM; generate() calls are serialized with a lock."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        dtype: str = "bfloat16",
        load_in_4bit: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.dtype = dtype
        self.load_in_4bit = load_in_4bit
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("loading_llm", model=self.model_name, device=self.device, four_bit=self.load_in_4bit)
        t0 = time.perf_counter()
        torch_dtype = getattr(torch, self.dtype, torch.bfloat16)
        if self.device == "cpu" and torch_dtype == torch.bfloat16:
            torch_dtype = torch.float32

        kwargs: dict[str, Any] = {"dtype": torch_dtype}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch_dtype, bnb_4bit_quant_type="nf4"
            )
            kwargs["device_map"] = {"": self.device}

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        if not self.load_in_4bit:
            model = model.to(self.device)
        model.eval()
        self._model = model
        logger.info("llm_loaded", model=self.model_name, seconds=round(time.perf_counter() - t0, 1))

    def unload(self) -> None:
        if self._model is not None:
            logger.info("unloading_llm", model=self.model_name)
            self._model = None
            self._tokenizer = None
            free_memory()

    def generate(self, system_prompt: str, prompt: str, max_new_tokens: int) -> tuple[str, dict[str, Any]]:
        """Greedy decode one chat turn. Returns (text, usage)."""
        import torch

        with self._lock:
            self.load()
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            input_ids = self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
            ).to(self._model.device)

            t0 = time.perf_counter()
            with torch.inference_mode():
                output = self._model.generate(
                    **input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
                )
            prompt_len = input_ids["input_ids"].shape[-1]
            new_tokens = output[0][prompt_len:]
            text = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            usage = {
                "prompt_tokens": int(prompt_len),
                "completion_tokens": int(new_tokens.shape[-1]),
                "latency_s": round(time.perf_counter() - t0, 2),
            }
            return text, usage


_hf_models: dict[str, HFChatModel] = {}
_hf_models_lock = threading.Lock()


def get_hf_model(model_name: str | None = None) -> HFChatModel:
    """Process-wide cache of HF chat models."""
    name = model_name or settings.llm.model
    with _hf_models_lock:
        if name not in _hf_models:
            _hf_models[name] = HFChatModel(
                name,
                device=settings.llm.device,
                dtype=settings.llm.dtype,
                load_in_4bit=settings.llm.load_in_4bit,
            )
        return _hf_models[name]


class ClinicalLLMClient:
    """Async client for clinical answer generation."""

    def __init__(
        self,
        backend: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        mock_generator: Callable[[str, str], str] | None = None,
        timeout: int | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.backend = (backend or settings.llm.backend).lower()
        self.model = model or settings.llm.model
        self.base_url = base_url or settings.llm.base_url
        self.api_key = api_key or settings.llm.api_key
        self.timeout = timeout or settings.llm.timeout
        self.max_retries = max_retries if max_retries is not None else settings.llm.max_retries
        self.mock_generator = mock_generator

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate an answer. Errors return FALLBACK_TEXT, which the audit sends to the DLQ."""
        if self.mock_generator is not None:
            return LLMResponse(text=self.mock_generator(prompt, system_prompt), model="mock-model")

        max_new = max_tokens or settings.llm.max_new_tokens
        try:
            if self.backend == "hf":
                hf = get_hf_model(self.model)
                text_out, usage = await asyncio.to_thread(hf.generate, system_prompt, prompt, max_new)
                return LLMResponse(text=text_out, model=self.model, raw_response=usage)
            if self.backend == "openai":
                return await self._generate_openai(prompt, system_prompt, temperature, max_new)
            if self.backend == "mock":
                return LLMResponse(text=FALLBACK_TEXT, model="mock-model")
            raise ValueError(f"Unknown LLM backend: {self.backend}")
        except Exception as e:
            logger.warning("llm_generation_failed", error=str(e), backend=self.backend, model=self.model)
            return LLMResponse(text=FALLBACK_TEXT, model=self.model, raw_response={"error": str(e)})

    async def _generate_openai(
        self, prompt: str, system_prompt: str, temperature: float, max_tokens: int
    ) -> LLMResponse:
        import httpx

        if not self.base_url:
            raise ValueError("LLM_BASE_URL must be set for the openai backend")
        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
            {"role": "user", "content": prompt}
        ]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}

        last_error: Exception | None = None
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            for attempt in range(self.max_retries + 1):
                try:
                    url = f"{self.base_url.rstrip('/')}/chat/completions"
                    resp = await http.post(url, json=payload, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                    return LLMResponse(
                        text=data["choices"][0]["message"]["content"] or "",
                        model=data.get("model", self.model),
                        raw_response={"usage": data.get("usage", {})},
                    )
                except Exception as e:
                    last_error = e
                    await asyncio.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"OpenAI-compatible endpoint failed: {last_error}")


# Default singleton client
_default_llm_client: ClinicalLLMClient | None = None


def get_llm_client() -> ClinicalLLMClient:
    """Get or create singleton ClinicalLLMClient."""
    global _default_llm_client
    if _default_llm_client is None:
        _default_llm_client = ClinicalLLMClient()
    return _default_llm_client


def set_mock_llm_generator(generator: Callable[[str, str], str] | None) -> None:
    """Set global mock generator for testing."""
    client = get_llm_client()
    client.mock_generator = generator
