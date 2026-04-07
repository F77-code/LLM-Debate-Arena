# LLM Debate Arena

A production-style REST API where two LLMs argue opposing sides of a topic across multiple rounds, while a third LLM acts as an impartial judge and delivers a structured verdict.

## Architecture

The project follows a strict three-layer architecture: the **API layer** (`app/api`) handles HTTP concerns and dependency injection; the **Service layer** (`app/services`) contains the `DebateEngine` orchestrator and prompt-building logic, with no knowledge of HTTP; and the **LLM layer** (`app/llm`) provides swappable adapters behind a common `BaseLLM` interface, loaded through a registry pattern — adding a new provider (Claude, Mistral, etc.) requires only creating a new class decorated with `@register("name")`.

```
app/
├── api/            # FastAPI routers
│   └── debate.py
├── core/           # Config (pydantic-settings) + structured logging
│   ├── config.py
│   └── logger.py
├── llm/            # Adapter pattern — one file per provider
│   ├── base.py          # Abstract BaseLLM
│   ├── registry.py      # get_llm("gpt") / get_llm("gemini")
│   ├── openai_adapter.py
│   └── gemini_adapter.py
├── models/         # Pydantic v2 request/response schemas
│   └── debate.py
├── services/       # Business logic, zero HTTP dependencies
│   ├── debate_engine.py
│   └── prompt_builder.py
└── main.py         # FastAPI app entry point
tests/
└── test_debate_engine.py  # Unit tests with stub LLMs (no real API calls)
```

## Features

- **Async everywhere** — all LLM calls use `async/await`; Gemini's sync SDK is offloaded to a thread pool
- **Retry logic** — 3 attempts with linear backoff on rate-limit and API errors
- **Registry pattern** — extensible to N models; add a new provider in ~30 lines
- **Layered architecture** — API / Services / LLM layers are strictly separated
- **Pydantic v2 validation** — request validation with clear error messages
- **Structured logging** — timestamped, level-tagged log lines for every LLM call

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your API keys
```

### 3. Run the server

```bash
uvicorn app.main:app --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive Swagger UI.

## Example Request

```bash
curl -X POST http://localhost:8000/debate \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "Artificial intelligence will replace most programmers by 2030",
    "pro_model": "gpt",
    "contra_model": "gemini",
    "judge_model": "gpt",
    "rounds": 3,
    "max_tokens": 300
  }'
```

### Example Response (abbreviated)

```json
{
  "topic": "Artificial intelligence will replace most programmers by 2030",
  "history": [
    { "role": "pro",    "content": "AI-powered coding assistants already…", "round": 1 },
    { "role": "contra", "content": "While AI augments productivity…",        "round": 1 },
    "..."
  ],
  "summary": "**Winner: CONTRA**\n\nThe CONTRA side presented more nuanced…"
}
```

## Running Tests

```bash
pytest -v
```

All tests use stub LLMs — no real API calls, no tokens consumed.

## Adding a New LLM Provider

1. Create `app/llm/myprovider_adapter.py`
2. Subclass `BaseLLM` and implement `async generate(...) -> str`
3. Decorate the class with `@register("myprovider")`
4. Import the module in `registry.py`'s lazy-import block

The new model is immediately available as `pro_model: "myprovider"` in requests.

## Environment Variables

| Variable            | Default            | Description                        |
|---------------------|--------------------|------------------------------------|
| `OPENAI_API_KEY`    | *(required)*       | OpenAI API key                     |
| `GEMINI_API_KEY`    | *(required)*       | Google Gemini API key              |
| `OPENAI_MODEL`      | `gpt-4o-mini`      | OpenAI model name                  |
| `GEMINI_MODEL`      | `gemini-1.5-flash` | Gemini model name                  |
| `LOG_LEVEL`         | `INFO`             | Logging level                      |
| `LLM_RETRY_ATTEMPTS`| `3`                | Retry attempts on LLM errors       |
| `LLM_RETRY_DELAY`   | `1.0`              | Base delay (seconds) between retries|
