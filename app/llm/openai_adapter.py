from app.core.config import settings
from app.llm.openai_compatible import OpenAICompatibleLLM
from app.llm.registry import register


@register("gpt")
class OpenAILLM(OpenAICompatibleLLM):
    """OpenAI adapter — defaults to gpt-4.1."""

    _provider_name = "OpenAI"

    def __init__(self) -> None:
        super().__init__(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
        )


if __name__ == "__main__":
    import asyncio

    async def _smoke_test():
        llm = OpenAILLM()
        print(await llm.generate("Say hello in one sentence.", max_tokens=50))

    asyncio.run(_smoke_test())
