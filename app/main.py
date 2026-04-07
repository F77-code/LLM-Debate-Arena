from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.debate import router as debate_router
from app.core.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("LLM Debate Arena started — visit /docs for interactive API docs")
    yield


app = FastAPI(
    title="LLM Debate Arena",
    description=(
        "A REST API where two LLMs debate a topic and a third one acts as judge. "
        "Extensible to N models via the registry pattern."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.include_router(debate_router)


@app.get("/health", tags=["meta"])
async def health() -> dict:
    return {"status": "ok"}
