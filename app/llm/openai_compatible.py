"""Shared async adapter for any OpenAI-compatible REST API.

OpenAI, xAI (Grok), and DeepSeek all expose the same /v1/chat/completions
interface.  Concrete adapters only need to supply the right base_url, api_key,
and model name.
"""

import asyncio
from typing import Any

import openai

from app.core.config import settings
from app.core.logger import get_logger
from app.llm.base import BaseLLM

logger = get_logger(__name__)


class OpenAICompatibleLLM(BaseLLM):
    """Reusable adapter for any provider that speaks the OpenAI Chat API."""

    # Subclasses should set a meaningful name for log messages.
    _provider_name: str = "openai-compatible"

    def __init__(self, *, api_key: str, model: str, base_url: str | None = None) -> None:
        client_kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = openai.AsyncOpenAI(**client_kwargs)
        self._model = model

    async def generate(self, prompt: str, max_tokens: int = 300) -> str:
        last_exc: Exception | None = None

        for attempt in range(1, settings.llm_retry_attempts + 1):
            try:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=0.8,
                )
                return response.choices[0].message.content or ""

            except openai.RateLimitError as exc:
                last_exc = exc
                wait = settings.llm_retry_delay * attempt
                logger.warning(
                    "%s RateLimitError (attempt %d/%d), retrying in %.1fs",
                    self._provider_name, attempt, settings.llm_retry_attempts, wait,
                )
                await asyncio.sleep(wait)

            except openai.APIError as exc:
                last_exc = exc
                wait = settings.llm_retry_delay * attempt
                logger.warning(
                    "%s APIError: %s (attempt %d/%d), retrying in %.1fs",
                    self._provider_name, exc, attempt, settings.llm_retry_attempts, wait,
                )
                await asyncio.sleep(wait)

        raise RuntimeError(
            f"{self._provider_name} failed after {settings.llm_retry_attempts} attempts"
        ) from last_exc
