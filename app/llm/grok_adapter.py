from app.core.config import settings
from app.llm.openai_compatible import OpenAICompatibleLLM
from app.llm.registry import register

_XAI_BASE_URL = "https://api.x.ai/v1"


@register("grok")
class GrokLLM(OpenAICompatibleLLM):
    """xAI Grok adapter — defaults to grok-3-mini.

    xAI exposes an OpenAI-compatible endpoint so we reuse OpenAICompatibleLLM
    and only swap the base_url and credentials.
    """

    _provider_name = "Grok"

    def __init__(self) -> None:
        super().__init__(
            api_key=settings.grok_api_key,
            model=settings.grok_model,
            base_url=_XAI_BASE_URL,
        )


if __name__ == "__main__":
    import asyncio

    async def _smoke_test():
        llm = GrokLLM()
        print(await llm.generate("Say hello in one sentence.", max_tokens=50))

    asyncio.run(_smoke_test())
