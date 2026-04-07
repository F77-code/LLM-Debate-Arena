import asyncio

import openai

from app.core.config import settings
from app.core.logger import get_logger
from app.llm.base import BaseLLM
from app.llm.registry import register

logger = get_logger(__name__)


@register("gpt")
class OpenAILLM(BaseLLM):
    """OpenAI adapter using the AsyncOpenAI client.

    Retries on RateLimitError and generic APIError with exponential backoff.
    """

    def __init__(self) -> None:
        self._client = openai.AsyncOpenAI(api_key=settings.openai_api_key)
        self._model = settings.openai_model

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
                    "OpenAI RateLimitError (attempt %d/%d), retrying in %.1fs",
                    attempt,
                    settings.llm_retry_attempts,
                    wait,
                )
                await asyncio.sleep(wait)

            except openai.APIError as exc:
                last_exc = exc
                wait = settings.llm_retry_delay * attempt
                logger.warning(
                    "OpenAI APIError: %s (attempt %d/%d), retrying in %.1fs",
                    exc,
                    attempt,
                    settings.llm_retry_attempts,
                    wait,
                )
                await asyncio.sleep(wait)

        raise RuntimeError(
            f"OpenAI failed after {settings.llm_retry_attempts} attempts"
        ) from last_exc


if __name__ == "__main__":
    import asyncio

    async def _smoke_test():
        llm = OpenAILLM()
        result = await llm.generate("Say hello in one sentence.", max_tokens=50)
        print(result)

    asyncio.run(_smoke_test())
