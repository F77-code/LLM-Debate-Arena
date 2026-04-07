from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # API keys
    openai_api_key: str = Field(default="", description="OpenAI API key")
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    anthropic_api_key: str = Field(default="", description="Anthropic Claude API key")
    grok_api_key: str = Field(default="", description="xAI Grok API key")
    deepseek_api_key: str = Field(default="", description="DeepSeek API key")

    # Default model names (override in .env to pin a specific version)
    openai_model: str = Field(default="gpt-4.1")
    gemini_model: str = Field(default="gemini-2.0-flash")
    anthropic_model: str = Field(default="claude-3-7-sonnet-20250219")
    grok_model: str = Field(default="grok-3-mini")
    deepseek_model: str = Field(default="deepseek-chat")

    # Retry / logging
    log_level: str = Field(default="INFO")
    llm_retry_attempts: int = Field(default=3)
    llm_retry_delay: float = Field(default=1.0)


settings = Settings()
