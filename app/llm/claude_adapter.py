import asyncio

import anthropic

from app.core.config import settings
from app.core.logger import get_logger
from app.llm.base import BaseLLM
from app.llm.registry import register

logger = get_logger(__name__)


@register("claude")
class ClaudeLLM(BaseLLM):
    """Anthropic Claude adapter — defaults to claude-3-7-sonnet-20250219.

    Uses the async Anthropic client. Retries on RateLimitError and APIError
    with linear backoff.
    """

    def __init__(self) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        self._model = settings.anthropic_model

    async def generate(self, prompt: str, max_tokens: int = 300) -> str:
        last_exc: Exception | None = None

        for attempt in range(1, settings.llm_retry_attempts + 1):
            try:
                message = await self._client.messages.create(
                    model=self._model,
                    max_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
                # Extract text from the first content block
                block = message.content[0]
                return block.text if hasattr(block, "text") else ""

            except anthropic.RateLimitError as exc:
                last_exc = exc
                wait = settings.llm_retry_delay * attempt
                logger.warning(
                    "Claude RateLimitError (attempt %d/%d), retrying in %.1fs",
                    attempt, settings.llm_retry_attempts, wait,
                )
                await asyncio.sleep(wait)

            except anthropic.APIError as exc:
                last_exc = exc
                wait = settings.llm_retry_delay * attempt
                logger.warning(
                    "Claude APIError: %s (attempt %d/%d), retrying in %.1fs",
                    exc, attempt, settings.llm_retry_attempts, wait,
                )
                await asyncio.sleep(wait)

        raise RuntimeError(
            f"Claude failed after {settings.llm_retry_attempts} attempts"
        ) from last_exc


if __name__ == "__main__":
    import asyncio

    async def _smoke_test():
        llm = ClaudeLLM()
        print(await llm.generate("Say hello in one sentence.", max_tokens=50))

    asyncio.run(_smoke_test())
