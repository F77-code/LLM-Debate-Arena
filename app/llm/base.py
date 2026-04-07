from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """Abstract base class for all LLM adapters.

    New providers (Claude, Mistral, etc.) only need to subclass this
    and implement `generate` — the rest of the system picks them up via
    the registry pattern in `registry.py`.
    """

    @abstractmethod
    async def generate(self, prompt: str, max_tokens: int = 300) -> str:
        """Generate a text response for the given prompt.

        Args:
            prompt: The full prompt to send to the model.
            max_tokens: Upper bound on tokens in the response.

        Returns:
            The model's response as a plain string.
        """
