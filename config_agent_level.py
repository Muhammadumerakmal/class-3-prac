"""
Part 4.1 — model configured at the AGENT level: passed directly into
Agent(model=...).

Every Agent instance carries its own model. Nothing on Runner or globally
needs to know which provider is in play — the model travels with the agent
object itself. This is the scope this course uses everywhere else in this
project, because it lets different agents in a multi-agent system each pick
whichever model fits their job.
"""

import os
import sys

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
from dotenv import load_dotenv, find_dotenv
from rich.console import Console

load_dotenv(find_dotenv())
sys.stdout.reconfigure(encoding="utf-8")  # Windows' default console codepage can't print emoji
console = Console()

# OpenAI's tracing dashboard expects an OpenAI key; disable it since we're on Gemini.
set_tracing_disabled(True)

client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

agent = Agent(
    name="Assistant",
    instructions="You only respond in haikus.",
    model=OpenAIChatCompletionsModel(model=os.getenv("GEMINI_MODEL"), openai_client=client),
)

if __name__ == "__main__":
    result = Runner.run_sync(agent, "In one sentence, what is agent-level model config?")
    console.print(result.final_output)
