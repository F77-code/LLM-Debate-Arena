# LLM Debate Arena

A production-style REST API where two LLMs argue opposing sides of a topic across multiple rounds, while a third LLM acts as an impartial judge and delivers a structured verdict.

Supports **5 providers out of the box**: OpenAI (GPT), Google (Gemini), Anthropic (Claude), xAI (Grok), and DeepSeek — mix and match freely per request.

## Architecture

The project follows a strict three-layer architecture: the **API layer** (`app/api`) handles HTTP concerns and dependency injection; the **Service layer** (`app/services`) contains the `DebateEngine` orchestrator and prompt-building logic, with no knowledge of HTTP; and the **LLM layer** (`app/llm`) provides swappable adapters behind a common `BaseLLM` interface, loaded through a registry pattern — adding a new provider requires only creating a new class decorated with `@register("name")`.

```
app/
├── api/
│   └── debate.py               POST /debate endpoint
├── core/
│   ├── config.py               pydantic-settings (API keys, model names, retry)
│   └── logger.py               structured logging
├── llm/
│   ├── base.py                 abstract BaseLLM
│   ├── registry.py             get_llm("gpt") / get_llm("gemini") / ...
│   ├── openai_compatible.py    shared base for OpenAI-protocol APIs
│   ├── openai_adapter.py       GPT-4.1  (gpt)
│   ├── gemini_adapter.py       Gemini 2.0 Flash  (gemini)
│   ├── claude_adapter.py       Claude 3.7 Sonnet  (claude)
│   ├── grok_adapter.py         Grok 3 Mini  (grok)
│   └── deepseek_adapter.py     DeepSeek-V3 / R1  (deepseek)
├── models/
│   └── debate.py               Pydantic v2 request/response schemas
├── services/
│   ├── debate_engine.py        orchestrator — zero HTTP dependencies
│   └── prompt_builder.py       pro / contra / judge prompts
└── main.py                     FastAPI entry point
tests/
└── test_debate_engine.py       6 unit tests, stub LLMs, no real API calls
```

## Supported Models

| Key         | Provider   | Default model                      | Notes                              |
|-------------|------------|------------------------------------|------------------------------------|
| `gpt`       | OpenAI     | `gpt-4.1`                          | Override via `OPENAI_MODEL`        |
| `gemini`    | Google     | `gemini-2.0-flash`                 | Override via `GEMINI_MODEL`        |
| `claude`    | Anthropic  | `claude-3-7-sonnet-20250219`       | Override via `ANTHROPIC_MODEL`     |
| `grok`      | xAI        | `grok-3-mini`                      | Override via `GROK_MODEL`          |
| `deepseek`  | DeepSeek   | `deepseek-chat` (V3)               | Use `deepseek-reasoner` for R1     |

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
# Edit .env — add only the keys for providers you plan to use
```

### 3. Run the server

```bash
uvicorn app.main:app --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive Swagger UI.

## Example Requests

**GPT vs Gemini, judged by Claude:**
```bash
curl -X POST http://localhost:8000/debate \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "Artificial intelligence will replace most programmers by 2030",
    "pro_model": "gpt",
    "contra_model": "gemini",
    "judge_model": "claude",
    "rounds": 3,
    "max_tokens": 300
  }'
```

**Grok vs DeepSeek, judged by GPT:**
```bash
curl -X POST http://localhost:8000/debate \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "Remote work is more productive than office work",
    "pro_model": "grok",
    "contra_model": "deepseek",
    "judge_model": "gpt",
    "rounds": 2,
    "max_tokens": 250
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
2. If it speaks the OpenAI protocol, extend `OpenAICompatibleLLM` and pass `base_url`
3. Otherwise, subclass `BaseLLM` and implement `async generate(...) -> str`
4. Decorate the class with `@register("myprovider")`
5. Add the lazy import to `registry.py`
6. Add `"myprovider"` to the `ModelName` literal in `app/models/debate.py`

## Environment Variables

| Variable              | Default                           | Description                            |
|-----------------------|-----------------------------------|----------------------------------------|
| `OPENAI_API_KEY`      | *(required for gpt)*              | OpenAI API key                         |
| `GEMINI_API_KEY`      | *(required for gemini)*           | Google Gemini API key                  |
| `ANTHROPIC_API_KEY`   | *(required for claude)*           | Anthropic API key                      |
| `GROK_API_KEY`        | *(required for grok)*             | xAI API key                            |
| `DEEPSEEK_API_KEY`    | *(required for deepseek)*         | DeepSeek API key                       |
| `OPENAI_MODEL`        | `gpt-4.1`                         | OpenAI model name                      |
| `GEMINI_MODEL`        | `gemini-2.0-flash`                | Gemini model name                      |
| `ANTHROPIC_MODEL`     | `claude-3-7-sonnet-20250219`      | Claude model name                      |
| `GROK_MODEL`          | `grok-3-mini`                     | Grok model name                        |
| `DEEPSEEK_MODEL`      | `deepseek-chat`                   | DeepSeek model name                    |
| `LOG_LEVEL`           | `INFO`                            | Logging level                          |
| `LLM_RETRY_ATTEMPTS`  | `3`                               | Retry attempts on LLM errors           |
| `LLM_RETRY_DELAY`     | `1.0`                             | Base delay (seconds) between retries   |
