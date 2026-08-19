"""
Part 4.3 — model configured at the GLOBAL level via set_default_openai_client.

Every Agent created afterward uses this client by default, unless it — or its
run — overrides it locally (Agent-level and Run-level both win over Global).
This is the broadest, least specific scope: one call configures the whole
process.
"""

import os
import sys

from agents import (
    Agent,
    AsyncOpenAI,
    Runner,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from dotenv import load_dotenv, find_dotenv
from rich.console import Console

load_dotenv(find_dotenv())
sys.stdout.reconfigure(encoding="utf-8")  # Windows' default console codepage can't print emoji
console = Console()

set_tracing_disabled(True)
set_default_openai_api("chat_completions")
set_default_openai_client(
    AsyncOpenAI(
        api_key=os.getenv("GEMINI_API_KEY"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
)

# No client wiring here at all — this agent picks up the global default set above.
agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant.",
    model=os.getenv("GEMINI_MODEL"),
)

if __name__ == "__main__":
    result = Runner.run_sync(agent, "In one sentence, what is global-level model config?")
    console.print(result.final_output)
