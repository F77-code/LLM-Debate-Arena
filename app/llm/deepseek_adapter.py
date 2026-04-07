from app.core.config import settings
from app.llm.openai_compatible import OpenAICompatibleLLM
from app.llm.registry import register

_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"


@register("deepseek")
class DeepSeekLLM(OpenAICompatibleLLM):
    """DeepSeek adapter — defaults to deepseek-chat (DeepSeek-V3).

    DeepSeek exposes an OpenAI-compatible endpoint.
    Switch to deepseek-reasoner in .env for the R1 reasoning model.
    """

    _provider_name = "DeepSeek"

    def __init__(self) -> None:
        super().__init__(
            api_key=settings.deepseek_api_key,
            model=settings.deepseek_model,
            base_url=_DEEPSEEK_BASE_URL,
        )


if __name__ == "__main__":
    import asyncio

    async def _smoke_test():
        llm = DeepSeekLLM()
        print(await llm.generate("Say hello in one sentence.", max_tokens=50))

    asyncio.run(_smoke_test())
