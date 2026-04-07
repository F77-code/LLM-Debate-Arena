from fastapi import HTTPException

from app.core.logger import get_logger
from app.llm.base import BaseLLM
from app.llm.registry import get_llm
from app.models.debate import DebateMessage, DebateRequest, DebateResponse
from app.services.prompt_builder import (
    build_contra_prompt,
    build_judge_prompt,
    build_pro_prompt,
)

logger = get_logger(__name__)


class DebateEngine:
    """Orchestrates a multi-round debate between two LLMs and judges the result.

    Each call to `run` is stateless — a fresh history list is created per request,
    making the engine safe to use as a singleton dependency in FastAPI.
    """

    async def run(self, req: DebateRequest) -> DebateResponse:
        try:
            pro_llm = get_llm(req.pro_model)
            contra_llm = get_llm(req.contra_model)
            judge_llm = get_llm(req.judge_model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        history: list[DebateMessage] = []

        for round_num in range(1, req.rounds + 1):
            logger.info("=== Round %d / %d ===", round_num, req.rounds)

            pro_answer = await self._call_llm(
                llm=pro_llm,
                prompt=build_pro_prompt(req.topic, history, round_num),
                max_tokens=req.max_tokens,
                label=f"round={round_num} role=pro",
            )
            history.append(
                DebateMessage(role="pro", content=pro_answer, round=round_num)
            )

            contra_answer = await self._call_llm(
                llm=contra_llm,
                prompt=build_contra_prompt(req.topic, history, round_num),
                max_tokens=req.max_tokens,
                label=f"round={round_num} role=contra",
            )
            history.append(
                DebateMessage(role="contra", content=contra_answer, round=round_num)
            )

        logger.info("Requesting judge verdict…")
        summary = await self._call_llm(
            llm=judge_llm,
            prompt=build_judge_prompt(req.topic, history),
            max_tokens=req.max_tokens * 2,
            label="role=judge",
        )

        return DebateResponse(topic=req.topic, history=history, summary=summary)

    async def _call_llm(
        self,
        *,
        llm: BaseLLM,
        prompt: str,
        max_tokens: int,
        label: str,
    ) -> str:
        try:
            result = await llm.generate(prompt, max_tokens=max_tokens)
        except RuntimeError as exc:
            logger.error("LLM call failed [%s]: %s", label, exc)
            raise HTTPException(
                status_code=502,
                detail=f"LLM unavailable ({label}): {exc}",
            ) from exc

        logger.info("[%s] response: %.100s…", label, result)
        return result
