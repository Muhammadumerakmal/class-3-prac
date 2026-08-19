# hello-agent — OpenAI Agents SDK Fundamentals

Working, **verified** code for every part of `openai-agents-sdk-fundamentals-guide.pdf`
— Zero to your first tool-using agent. Where the PDF shows you a snippet, this
repo has the runnable file it belongs to, plus real output captured from
actually executing it against Gemini (not hypothetical output).

## Contents

- [Quick start](#quick-start)
- [How this differs from the PDF](#how-this-differs-from-the-pdf)
- [Part 1 — OpenAI, the default provider](#part-1--openai-the-default-provider-hello_openaipy)
- [Part 2 — Gemini, a different provider](#part-2--gemini-a-different-provider-hello_geminipy)
- [Part 3 — Runner and asyncio](#part-3--runner-and-asyncio-runner_asyncpy)
- [Part 4 — Model configuration: Agent / Run / Global](#part-4--model-configuration-agent--run--global)
- [Part 5 — Tool use with @function_tool](#part-5--tool-use-with-function_tool-tool_usepy)
- [Part 6 — Model settings](#part-6--model-settings-model_settingspy)
- [Part 7 — Local context](#part-7--local-context-local_contextpy)
- [Part 8 — Capstone agent](#part-8--capstone-agent-capstone_agentpy)
- [Recap](#recap)
- [Project layout](#project-layout)
- [Troubleshooting](#troubleshooting)

## Quick start

Requires **Python 3.11+** and **uv**.

```bash
uv sync
cp .env.example .env
```

Fill in `.env`:

```env
OPENAI_API_KEY=       # only needed for hello_openai.py
GEMINI_API_KEY=...    # from https://aistudio.google.com/apikey
GEMINI_MODEL=gemini-3.6-flash
```

`.env` is gitignored — never commit it. `.env.example` mirrors its shape with
no real keys, safe to commit. Then run any script standalone:

```bash
uv run hello_gemini.py
uv run tool_use.py
uv run capstone_agent.py
# ...etc — see the table under each Part below
```

## How this differs from the PDF

The guide is a great walkthrough, but reading it isn't the same as running
it. Building this repo surfaced a few things worth calling out explicitly:

- **Model name.** The PDF's samples use `gemini-2.5-flash` / `gemini-2.0-flash`.
  Both are on Google's deprecation track. `gemini-3.6-flash` is the current
  GA flash-tier model (checked against
  [ai.google.dev/gemini-api/docs/models](https://ai.google.dev/gemini-api/docs/models)),
  so every script here reads `GEMINI_MODEL` from `.env` instead of
  hardcoding a model string.
- **Windows console + emoji.** Running `hello_gemini.py` for real the first
  time crashed with `UnicodeEncodeError: 'charmap' codec can't encode
  character '\U0001f680'` — Gemini's answer contained a 🚀, and Windows'
  default console codepage (cp1252) can't print it. Every script calls
  `sys.stdout.reconfigure(encoding="utf-8")` before printing anything, which
  the PDF's snippets don't need to mention because it's Windows-specific.
- **Output formatting.** All scripts render through
  [`rich`](https://github.com/Textualize/rich) — Markdown-rendered agent
  answers, `console.rule()` section headers for multi-run demos, and an
  actual table for the capstone agent's tool-selection results — instead of
  bare `print()`.
- **Capstone tools.** Part 8's capstone explicitly asks for tools other than
  `get_weather`/`add`. This repo's `capstone_agent.py` uses `convert_currency`
  and `word_count`, and prints which tool the agent picked for each of three
  test prompts (verified live, see [below](#part-8--capstone-agent-capstone_agentpy)).

## Part 1 — OpenAI, the default provider (`hello_openai.py`)

The Agents SDK is built by OpenAI, so OpenAI needs no client wiring at all —
just an `OPENAI_API_KEY` in the environment.

```python
agent = Agent(name="Assistant", instructions="You are a helpful assistant.")
result = Runner.run_sync(agent, "Write a haiku about recursion in programming.")
```

Three things happen: `Agent(...)` defines *who* the agent is (name + system
prompt), `Runner.run_sync(...)` sends the prompt and blocks for the reply,
and `result.final_output` is the text answer. If you don't pass `model=`,
the SDK falls back to its built-in default OpenAI model.

```bash
uv run hello_openai.py
```

## Part 2 — Gemini, a different provider (`hello_gemini.py`)

The SDK only ships OpenAI wiring, but it can talk to **any** provider that
exposes an OpenAI-compatible Chat Completions API — Gemini does. `AsyncOpenAI`
is just an HTTP client shaped for that API contract; pointing its `base_url`
at Gemini instead of OpenAI is the entire trick:

```python
external_client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
llm_model = OpenAIChatCompletionsModel(model=os.getenv("GEMINI_MODEL"), openai_client=external_client)
agent = Agent(name="Assistant", model=llm_model)
```

`Agent`, `Runner`, `.final_output` — none of it changes from Part 1. **That's
the point**: the provider is a pluggable `model`, not something baked into
the agent.

```bash
uv run hello_gemini.py
```

## Part 3 — Runner and asyncio (`runner_async.py`)

Every LLM call is a network request — I/O-bound waiting, not CPU work. That's
exactly what `asyncio` is for: the event loop can have several requests in
flight instead of blocking dead on each one. `Runner.run_sync` (Parts 1–2) is
a convenience wrapper around `asyncio.run(Runner.run(...))`; this file uses
the underlying async call directly, plus `asyncio.gather` to fire two
prompts at the same agent concurrently:

```python
async def run_concurrent() -> None:
    results = await asyncio.gather(
        Runner.run(agent, "What is Python?"),
        Runner.run(agent, "What is an AI agent?"),
    )
```

Both prompts are in flight to Gemini at the same time — only possible
because `Runner.run` is a real coroutine. (Each call builds its own
`AsyncOpenAI` client rather than sharing one — httpx's connection pool binds
to whichever event loop touches it first, and `asyncio.run()` starts a new
loop each call, so a shared client hangs the second/third call.)

```bash
uv run runner_async.py
```

## Part 4 — Model configuration: Agent / Run / Global

Three scopes for choosing which LLM backs an agent, most specific wins:
**Agent > Run > Global**.

| File | Scope | Idea |
| --- | --- | --- |
| `config_agent_level.py` | Agent | `model=` passed straight into `Agent(...)`. The model travels with the agent object — different agents in one app can each run a different model. **This project uses this scope everywhere else**, per the guide's own recommendation for multi-agent systems. |
| `config_run_level.py` | Run | `RunConfig(model=...)` passed to `Runner.run_sync(..., run_config=...)`. The agent itself stays unconfigured; the override applies to just that one call — good for A/B testing a model without touching the agent definition. |
| `config_global_level.py` | Global | `set_default_openai_client(...)` once, up front. Every agent created afterward uses it by default unless Agent- or Run-level config overrides it locally. |

```bash
uv run config_agent_level.py
uv run config_run_level.py
uv run config_global_level.py
```

## Part 5 — Tool use with `@function_tool` (`tool_use.py`)

`@function_tool` turns a plain Python function into something the LLM can
call: the function name becomes the tool's name, the docstring becomes its
description (what tells the LLM *when* to use it), and the type hints
generate the JSON schema for its parameters.

```python
@function_tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    return f"The weather in {city} is sunny and 25°C."
```

What actually happens: the SDK sends your prompt *and* the tool schemas to
the LLM → the model responds "call `get_weather(city="Lahore")`" instead of
text → the SDK runs your real Python function and feeds the result back →
the model writes the final answer. `Runner.run_sync` only returns once that
whole loop is done.

**Verified output** (`uv run tool_use.py`, question: *"What's 42 plus 58,
and what's the weather in Lahore?"*) — the agent called both `add` and
`get_weather` in one turn:

```
42 plus 58 is 100.
The current weather in Lahore is sunny and 25°C.
```

## Part 6 — Model settings (`model_settings.py`)

Part 4 decides *which* model runs the agent; `ModelSettings` decides *how*
it behaves once running:

- **`temperature`** — the creativity dial. `0.1` stays focused and nearly
  repeatable; `1.9` (Gemini allows up to `2.0`) varies wildly run to run.
- **`tool_choice`** — `"auto"` (model decides, the default), `"required"`
  (must call a tool before answering — good when guessing is worse than
  failing), or `"none"` (schema is still visible, but calling it is
  forbidden — the model does the arithmetic itself instead).
- **`max_tokens`** — a hard length ceiling. It cuts the answer off
  mid-sentence rather than asking the model to be brief; put "answer in two
  sentences" in `instructions` for actual brevity.

```bash
uv run model_settings.py
```

## Part 7 — Local context (`local_context.py`)

Tools sometimes need data the LLM shouldn't be inventing — a user ID, a DB
handle. `Runner.run(..., context=...)` wraps a plain Python object (usually
a `dataclass`) in a `RunContextWrapper` that every tool in the run receives
as its first argument:

```python
@function_tool
async def fetch_user_age(wrapper: RunContextWrapper[UserInfo]) -> str:
    """Returns the age of the user."""
    return f"User {wrapper.context.name} is 47 years old"
```

The prompt never mentions the user's name — the SDK strips the `wrapper`
parameter out of the schema sent to the model, so it calls
`fetch_user_age()` with **zero** arguments and can't see or invent the
user's identity:

```python
>>> fetch_user_age.params_json_schema
{'properties': {}, 'title': 'fetch_user_age_args', 'type': 'object', ...}
```

Compare that empty schema with `get_weather`'s in Part 5, where `city` *is*
in the schema — because the model is meant to supply that one. Rule of
thumb: if the LLM needs to know it, it belongs in `instructions` or the
input message; if a tool needs it without the LLM inventing it, it belongs
in `context`.

```bash
uv run local_context.py
```

## Part 8 — Capstone agent (`capstone_agent.py`)

An async, Gemini-backed CLI agent with two original tools — `convert_currency`
(fixed reference rates) and `word_count` — run against three prompts chosen
to exercise each path plus the no-tool path. **Verified output**
(`uv run capstone_agent.py`):

| Prompt | Tool called | Why |
| --- | --- | --- |
| "Convert 5000 PKR to USD." | `convert_currency` | Needs a real computation over a specific number — not something to guess. |
| "How many words are in this sentence: 'the quick brown fox jumps over the lazy dog'?" | `word_count` | The sentence itself is the tool's input; counting reliably needs the actual function, not the model's guess. |
| "What's a good one-sentence description of an AI agent?" | *(none)* | No live data or computation needed — answered straight from the model. |

```bash
uv run capstone_agent.py
```

## Recap

| Concept | What it gives you | File(s) |
| --- | --- | --- |
| `Agent(name, instructions, model, tools)` | Defines who the agent is and what it can use | all |
| `Runner.run_sync` / `run` / `run_streamed` | Actually executes the agent against an LLM | `hello_openai.py`, `runner_async.py` |
| `asyncio` | Lets LLM calls (network I/O) run without blocking | `runner_async.py` |
| Agent / Run / Global model config | Three scopes for choosing which LLM backs an agent | `config_*.py` |
| `@function_tool` | Turns a Python function into something the agent can call mid-conversation | `tool_use.py`, `capstone_agent.py` |
| `ModelSettings(temperature, tool_choice, max_tokens)` | Tunes how the chosen model behaves on a given run | `model_settings.py` |
| `RunContextWrapper` + `context=` | Passes your own data to tools without ever showing it to the LLM | `local_context.py` |

## Project layout

```
├── README.md
├── pyproject.toml
├── .env.example
├── .env                      # gitignored
├── hello_openai.py           # Part 1
├── hello_gemini.py           # Part 2
├── runner_async.py           # Part 3
├── config_agent_level.py     # Part 4.1
├── config_run_level.py       # Part 4.2
├── config_global_level.py    # Part 4.3
├── tool_use.py                # Part 5
├── model_settings.py         # Part 6
├── local_context.py          # Part 7
└── capstone_agent.py         # Part 8 (capstone)
```

## Troubleshooting

- **`UnicodeEncodeError: 'charmap' codec can't encode character ...`** — this
  is the Windows-console-vs-emoji issue described above. Every script here
  already works around it; if you copy code out of this repo into a new
  script, carry `sys.stdout.reconfigure(encoding="utf-8")` with it.
- **`401 ACCESS_TOKEN_TYPE_UNSUPPORTED`** — you passed a Google OAuth access
  token instead of a Gemini API key. Get a real key (starts `AIzaSy...`) from
  [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
- **`429 RESOURCE_EXHAUSTED`** — Gemini's free tier caps flash models at a
  daily request quota plus a per-minute burst limit. Running every script in
  this repo back-to-back can hit it; it resets in ~24h.
