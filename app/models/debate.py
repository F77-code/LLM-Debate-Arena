from typing import Literal
from pydantic import BaseModel, Field


class DebateRequest(BaseModel):
    topic: str = Field(..., min_length=5, description="Topic to debate")
    pro_model: Literal["gpt", "gemini"] = Field(
        default="gpt", description="Model arguing FOR the topic"
    )
    contra_model: Literal["gpt", "gemini"] = Field(
        default="gemini", description="Model arguing AGAINST the topic"
    )
    judge_model: Literal["gpt", "gemini"] = Field(
        default="gpt", description="Model acting as judge"
    )
    rounds: int = Field(default=3, ge=1, le=10, description="Number of debate rounds")
    max_tokens: int = Field(
        default=300, ge=50, le=2000, description="Max tokens per LLM response"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "topic": "Artificial intelligence will replace most programmers by 2030",
                "pro_model": "gpt",
                "contra_model": "gemini",
                "judge_model": "gpt",
                "rounds": 3,
                "max_tokens": 300,
            }
        }
    }


class DebateMessage(BaseModel):
    role: Literal["pro", "contra"]
    content: str
    round: int


class DebateResponse(BaseModel):
    topic: str
    history: list[DebateMessage]
    summary: str
