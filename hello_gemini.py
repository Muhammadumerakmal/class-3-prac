"""
Part 2 — same agent, different provider.

Gemini exposes an OpenAI-compatible Chat Completions endpoint, so AsyncOpenAI
(just an HTTP client shaped for that API contract) works against it if you
point base_url at Gemini instead of OpenAI. OpenAIChatCompletionsModel wraps
that client so the Agent can use it like any other model. Nothing about
Agent or Runner changes from hello_openai.py — only the model object does.
"""

import os
import sys

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, Runner
from dotenv import load_dotenv, find_dotenv
from rich.console import Console
from rich.markdown import Markdown

load_dotenv(find_dotenv())
sys.stdout.reconfigure(encoding="utf-8")  # Windows' default console codepage can't print emoji
console = Console()

external_client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

llm_model = OpenAIChatCompletionsModel(
    model=os.getenv("GEMINI_MODEL"),
    openai_client=external_client,
)

agent = Agent(name="Assistant", model=llm_model)

if __name__ == "__main__":
    result = Runner.run_sync(agent, "Welcome and motivate me to learn Agentic AI.")
    console.rule("[bold]Agent Response[/]")
    console.print(Markdown(result.final_output))
