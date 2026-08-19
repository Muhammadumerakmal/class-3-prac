
# hello-agent — OpenAI Agents SDK Fundamentals

Working code for `openai-agents-sdk-fundamentals-guide.pdf` — Parts 0-8. Every
script is standalone and runs on **Gemini** via its OpenAI-compatible endpoint
(agent-level model config), except `hello_openai.py` which needs a real
OpenAI key.

## Setup

Requires **Python 3.11+** and **uv**.

```bash
uv sync
cp .env.example .env
```

Fill in `.env`:

```env
OPENAI_API_KEY=       # only needed for hello_openai.py
GEMINI_API_KEY=...    # from https://aistudio.google.com/apikey — must start with AIzaSy...
GEMINI_MODEL=gemini-3.6-flash
```

`.env` is gitignored — never commit it. `.env.example` mirrors its shape with
no real keys, safe to commit.

**Note:** the PDF guide's own code samples use `gemini-2.5-flash` /
`gemini-2.0-flash`. Those are on Google's deprecation track; `gemini-3.6-flash`
is the current GA flash-tier model (checked against
[ai.google.dev/gemini-api/docs/models](https://ai.google.dev/gemini-api/docs/models)),
so that's what `.env.example` defaults to here.

## Running things

| Script | Guide part | What it shows |
| --- | --- | --- |
| `hello_openai.py` | 1 | Simplest agent, SDK's default OpenAI provider |
| `hello_gemini.py` | 2 | Same agent, swapped to Gemini — only the model object changes |
| `runner_async.py` | 3 | `Runner.run` inside `async def`, plus `asyncio.gather` for concurrent calls |
| `config_agent_level.py` | 4.1 | Model bound directly on `Agent(model=...)` |
| `config_run_level.py` | 4.2 | Model bound via `RunConfig`, agent left unconfigured |
| `config_global_level.py` | 4.3 | Model set process-wide via `set_default_openai_client` |
| `tool_use.py` | 5 | `@function_tool` — `get_weather` + `add`, both called in one turn |
| `model_settings.py` | 6 | `temperature`, `tool_choice`, `max_tokens` demos |
| `local_context.py` | 7 | `RunContextWrapper` — data tools see that the LLM never does |
| `capstone_agent.py` | 8 (capstone) | Original two-tool CLI agent: `convert_currency` + `word_count` |

```bash
uv run hello_gemini.py
uv run tool_use.py
uv run capstone_agent.py
# ...etc
```

## Project layout

```
├── README.md
├── pyproject.toml
├── .env.example
├── .env                      # gitignored
├── hello_openai.py
├── hello_gemini.py
├── runner_async.py
├── config_agent_level.py
├── config_run_level.py
├── config_global_level.py
├── tool_use.py
├── model_settings.py
├── local_context.py
└── capstone_agent.py
```
