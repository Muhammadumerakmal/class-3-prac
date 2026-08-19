"""
Part 1 — the simplest possible agent, on the SDK's default provider (OpenAI).

No custom client, no model= override: the SDK finds OPENAI_API_KEY in the
environment on its own and talks to OpenAI's built-in default model.
"""

import sys

from agents import Agent, Runner
from dotenv import load_dotenv, find_dotenv
from rich.console import Console
from rich.markdown import Markdown

load_dotenv(find_dotenv())
sys.stdout.reconfigure(encoding="utf-8")  # Windows' default console codepage can't print emoji
console = Console()

agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant.",
)

if __name__ == "__main__":
    result = Runner.run_sync(agent, "Write a haiku about recursion in programming.")
    console.print(Markdown(result.final_output))
