import asyncio

import google.generativeai as genai
from google.generativeai.types import GenerationConfig
from google.api_core.exceptions import GoogleAPIError, ResourceExhausted

from app.core.config import settings
from app.core.logger import get_logger
from app.llm.base import BaseLLM
from app.llm.registry import register

logger = get_logger(__name__)


@register("gemini")
class GeminiLLM(BaseLLM):
    """Google Gemini adapter using the google-generativeai SDK.

    Defaults to gemini-2.0-flash (fast, free-tier friendly).
    Runs the synchronous SDK call in a thread pool to keep the event loop free.
    Retries on ResourceExhausted (quota) and generic GoogleAPIError.
    """

    def __init__(self) -> None:
        genai.configure(api_key=settings.gemini_api_key)
        self._model = genai.GenerativeModel(settings.gemini_model)

    async def generate(self, prompt: str, max_tokens: int = 300) -> str:
        generation_config = GenerationConfig(max_output_tokens=max_tokens)
        last_exc: Exception | None = None

        for attempt in range(1, settings.llm_retry_attempts + 1):
            try:
                # google-generativeai SDK is sync; offload to thread pool
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(
                    None,
                    lambda: self._model.generate_content(
                        prompt, generation_config=generation_config
                    ),
                )
                return response.text or ""

            except ResourceExhausted as exc:
                last_exc = exc
                wait = settings.llm_retry_delay * attempt
                logger.warning(
                    "Gemini ResourceExhausted (attempt %d/%d), retrying in %.1fs",
                    attempt,
                    settings.llm_retry_attempts,
                    wait,
                )
                await asyncio.sleep(wait)

            except GoogleAPIError as exc:
                last_exc = exc
                wait = settings.llm_retry_delay * attempt
                logger.warning(
                    "Gemini GoogleAPIError: %s (attempt %d/%d), retrying in %.1fs",
                    exc,
                    attempt,
                    settings.llm_retry_attempts,
                    wait,
                )
                await asyncio.sleep(wait)

        raise RuntimeError(
            f"Gemini failed after {settings.llm_retry_attempts} attempts"
        ) from last_exc


if __name__ == "__main__":
    import asyncio

    async def _smoke_test():
        llm = GeminiLLM()
        result = await llm.generate("Say hello in one sentence.", max_tokens=50)
        print(result)

    asyncio.run(_smoke_test())
