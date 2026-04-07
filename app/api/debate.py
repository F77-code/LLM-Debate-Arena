from functools import lru_cache

from fastapi import APIRouter, Depends

from app.models.debate import DebateRequest, DebateResponse
from app.services.debate_engine import DebateEngine

router = APIRouter(prefix="/debate", tags=["debate"])


@lru_cache(maxsize=1)
def _get_engine() -> DebateEngine:
    return DebateEngine()


@router.post(
    "",
    response_model=DebateResponse,
    summary="Run a debate between two LLMs",
    description=(
        "Starts a multi-round debate on the given `topic`. "
        "`pro_model` argues in favour, `contra_model` argues against, "
        "`judge_model` evaluates and returns a structured verdict."
    ),
)
async def run_debate(
    request: DebateRequest,
    engine: DebateEngine = Depends(_get_engine),
) -> DebateResponse:
    return await engine.run(request)
