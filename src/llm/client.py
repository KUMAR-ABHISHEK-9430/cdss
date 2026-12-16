"""
LLM Client Abstraction — Phase 4 Task 4.6 / 4.13

Provides an asynchronous client interface for clinical generation using LangChain ChatOpenAI.
Connects directly to CLIProxyAPI or OpenAI-compatible endpoints with strict deterministic sampling
(temperature=0.0) and mock test modes.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config import settings

logger = structlog.get_logger(__name__)

# CLIProxyAPI
CLI_PROXY_API_KEY = "123456"
CLI_PROXY_BASE_URL = "http://127.0.0.1:8317/v1"
MODEL_NAME = "gemini-3.8-flash-high"

# Default ChatOpenAI instance as requested
llm = ChatOpenAI(
    model=MODEL_NAME,
    base_url=CLI_PROXY_BASE_URL,
    api_key=CLI_PROXY_API_KEY,
    # Increase this because document images can take time.
    timeout=120,
    # LangChain/OpenAI retry mechanism.
    max_retries=2,
    temperature=0.0,
)


class LLMResponse:
    """Standardized response from the LLM client."""

    def __init__(self, text: str, model: str, raw_response: Optional[dict] = None) -> None:
        self.text = text
        self.model = model
        self.raw_response = raw_response or {}


class ClinicalLLMClient:
    """
    Async client for clinical LLM inference using LangChain ChatOpenAI.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        mock_generator: Optional[Callable[[str, str], str]] = None,
        timeout: int = 120,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url or os.getenv("LLM_BASE_URL", getattr(settings.llm, "base_url", CLI_PROXY_BASE_URL))
        self.api_key = api_key or os.getenv("LLM_API_KEY", getattr(settings.llm, "api_key", CLI_PROXY_API_KEY))
        self.model = model or os.getenv("LLM_MODEL", getattr(settings.llm, "model", MODEL_NAME))
        self.timeout = timeout
        self.max_retries = max_retries
        self.mock_generator = mock_generator

    def get_chat_model(self, temperature: float = 0.0) -> ChatOpenAI:
        """Create configured LangChain ChatOpenAI instance."""
        return ChatOpenAI(
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
            max_retries=self.max_retries,
            temperature=temperature,
        )

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """
        Generate completion for a clinical prompt using LangChain ChatOpenAI.

        Args:
            prompt: Formatted user prompt with context.
            system_prompt: Grounding and safety instructions.
            temperature: Sampling temperature (strictly 0.0 for clinical deterministic output).
            max_tokens: Maximum tokens in completion.

        Returns:
            LLMResponse object containing text.
        """
        if self.mock_generator is not None:
            text_out = self.mock_generator(prompt, system_prompt)
            return LLMResponse(text=text_out, model="mock-model")

        try:
            chat_model = self.get_chat_model(temperature=temperature)
            messages = []
            if system_prompt:
                messages.append(SystemMessage(content=system_prompt))
            messages.append(HumanMessage(content=prompt))

            response = await chat_model.ainvoke(messages)
            text_out = response.content if isinstance(response.content, str) else str(response.content)

            raw_meta = getattr(response, "response_metadata", {}) or {}

            return LLMResponse(
                text=text_out,
                model=self.model,
                raw_response=raw_meta,
            )
        except Exception as e:
            logger.warning("llm_api_call_failed", error=str(e), model=self.model)
            return LLMResponse(
                text="Unable to generate response due to inference service unavailability.",
                model=self.model,
                raw_response={"error": str(e)},
            )


# Default singleton client
_default_llm_client: Optional[ClinicalLLMClient] = None


def get_llm_client() -> ClinicalLLMClient:
    """Get or create singleton ClinicalLLMClient."""
    global _default_llm_client
    if _default_llm_client is None:
        _default_llm_client = ClinicalLLMClient()
    return _default_llm_client


def set_mock_llm_generator(generator: Optional[Callable[[str, str], str]]) -> None:
    """Set global mock generator for testing."""
    client = get_llm_client()
    client.mock_generator = generator

