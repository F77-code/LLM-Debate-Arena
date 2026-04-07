"""Unit tests for DebateEngine using a stub LLM (no real API calls)."""

import pytest

from app.llm.base import BaseLLM
from app.models.debate import DebateRequest, DebateResponse
from app.services.debate_engine import DebateEngine


class StubLLM(BaseLLM):
    """Deterministic stub that returns a fixed string for every call."""

    def __init__(self, response: str = "stub response") -> None:
        self._response = response
        self.call_count = 0

    async def generate(self, prompt: str, max_tokens: int = 300) -> str:
        self.call_count += 1
        return self._response


class FailingLLM(BaseLLM):
    """Always raises RuntimeError to simulate an unrecoverable LLM failure."""

    async def generate(self, prompt: str, max_tokens: int = 300) -> str:
        raise RuntimeError("simulated LLM failure")


def _make_engine_with_stubs(
    pro_stub: BaseLLM,
    contra_stub: BaseLLM,
    judge_stub: BaseLLM,
) -> DebateEngine:
    """Return a DebateEngine whose `get_llm` is monkey-patched to use stubs."""
    engine = DebateEngine()

    def fake_get_llm(name: str) -> BaseLLM:
        return {"gpt": pro_stub, "gemini": contra_stub, "judge": judge_stub}[name]

    engine._get_llm = fake_get_llm  # type: ignore[attr-defined]
    return engine


async def _run_with_stubs(
    pro_stub: BaseLLM,
    contra_stub: BaseLLM,
    judge_stub: BaseLLM,
    rounds: int = 3,
) -> DebateResponse:
    """Helper: patch get_llm at the module level and run the engine.

    Both pro_model and judge_model are "gpt", so we use a call-order queue
    to return the right stub: first "gpt" call → pro, second → judge.
    """
    from collections import deque
    import app.services.debate_engine as engine_module

    original = engine_module.get_llm

    # get_llm is called 3 times: pro, contra, judge
    gpt_queue: deque[BaseLLM] = deque([pro_stub, judge_stub])
    gemini_queue: deque[BaseLLM] = deque([contra_stub])

    def patched(name: str) -> BaseLLM:
        if name == "gpt":
            return gpt_queue.popleft()
        return gemini_queue.popleft()

    engine_module.get_llm = patched  # type: ignore[assignment]
    try:
        req = DebateRequest(
            topic="Python is better than JavaScript",
            pro_model="gpt",
            contra_model="gemini",
            judge_model="gpt",
            rounds=rounds,
            max_tokens=50,
        )
        return await DebateEngine().run(req)
    finally:
        engine_module.get_llm = original  # type: ignore[assignment]


class TestDebateEngineHistory:
    async def test_rounds_3_produces_6_messages(self):
        """3 rounds must produce exactly 6 history entries (pro + contra per round)."""
        pro = StubLLM("I am pro")
        contra = StubLLM("I am contra")
        judge = StubLLM("The winner is pro")

        response = await _run_with_stubs(pro, contra, judge, rounds=3)

        assert len(response.history) == 6

    async def test_history_alternates_roles(self):
        """History messages must alternate pro/contra starting with pro."""
        pro = StubLLM("pro argument")
        contra = StubLLM("contra argument")

        response = await _run_with_stubs(pro, contra, pro, rounds=2)

        roles = [msg.role for msg in response.history]
        assert roles == ["pro", "contra", "pro", "contra"]

    async def test_round_numbers_are_correct(self):
        """Each DebateMessage should carry the correct round number."""
        response = await _run_with_stubs(StubLLM(), StubLLM(), StubLLM(), rounds=2)

        round_numbers = [msg.round for msg in response.history]
        assert round_numbers == [1, 1, 2, 2]


class TestDebateEngineContent:
    async def test_response_contains_summary(self):
        """DebateResponse.summary must be the judge's output."""
        judge_text = "The PRO side wins convincingly."
        response = await _run_with_stubs(
            StubLLM("arg"), StubLLM("counter"), StubLLM(judge_text), rounds=1
        )

        assert response.summary == judge_text

    async def test_response_topic_preserved(self):
        topic = "AI will surpass human intelligence"
        import app.services.debate_engine as engine_module

        original = engine_module.get_llm
        engine_module.get_llm = lambda _: StubLLM()  # type: ignore[assignment]
        try:
            req = DebateRequest(topic=topic, rounds=1)
            resp = await DebateEngine().run(req)
            assert resp.topic == topic
        finally:
            engine_module.get_llm = original  # type: ignore[assignment]


class TestDebateEngineLLMFailure:
    async def test_llm_failure_raises_http_502(self):
        """A RuntimeError from the LLM layer must become an HTTP 502."""
        from fastapi import HTTPException

        import app.services.debate_engine as engine_module

        original = engine_module.get_llm
        engine_module.get_llm = lambda _: FailingLLM()  # type: ignore[assignment]
        try:
            req = DebateRequest(topic="Topic that will fail", rounds=1)
            with pytest.raises(HTTPException) as exc_info:
                await DebateEngine().run(req)
            assert exc_info.value.status_code == 502
        finally:
            engine_module.get_llm = original  # type: ignore[assignment]
