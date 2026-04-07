from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.llm.base import BaseLLM

_registry: dict[str, type["BaseLLM"]] = {}


def register(name: str):
    """Class decorator that registers an LLM adapter under a given name."""

    def decorator(cls: type["BaseLLM"]) -> type["BaseLLM"]:
        _registry[name] = cls
        return cls

    return decorator


def get_llm(name: str) -> "BaseLLM":
    """Instantiate and return a registered LLM adapter by name.

    Supported names: "gpt", "gemini", "claude", "grok", "deepseek".
    Extend the registry by decorating new adapter classes with @register("name").

    Raises:
        ValueError: If the requested model name is not registered.
    """
    # Lazy imports — each module self-registers via @register on import.
    import app.llm.openai_adapter   # noqa: F401
    import app.llm.gemini_adapter   # noqa: F401
    import app.llm.claude_adapter   # noqa: F401
    import app.llm.grok_adapter     # noqa: F401
    import app.llm.deepseek_adapter  # noqa: F401

    if name not in _registry:
        available = ", ".join(sorted(_registry.keys()))
        raise ValueError(
            f"Unknown LLM '{name}'. Available adapters: {available}"
        )

    return _registry[name]()
