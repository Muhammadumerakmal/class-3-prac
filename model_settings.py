"""
Part 6 — ModelSettings: temperature, tool_choice, max_tokens.

Model config (Part 4) decides *which* model runs the agent. ModelSettings
decides *how* that model behaves once it's running. Three demos, same
Gemini model throughout:

  1. temperature   — low (0.1) vs high (1.9): focused/repeatable vs varied.
  2. tool_choice    — "auto" / "required" / "none" against one tool.
  3. max_tokens     — a hard length ceiling (cuts off mid-sentence, doesn't
                       ask the model to be concise).
"""

import os
import sys

from agents import Agent, AsyncOpenAI, ModelSettings, OpenAIChatCompletionsModel, Runner, function_tool
from dotenv import load_dotenv, find_dotenv
from rich.console import Console

load_dotenv(find_dotenv())
sys.stdout.reconfigure(encoding="utf-8")  # Windows' default console codepage can't print emoji
console = Console()

client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
llm_model = OpenAIChatCompletionsModel(model=os.getenv("GEMINI_MODEL"), openai_client=client)


@function_tool
def calculate_area(length: float, width: float) -> str:
    """Calculate the area of a rectangle."""
    return f"Area = {length} x {width} = {length * width} square units"


def demo_temperature() -> None:
    question = "Tell me about AI in 2 sentences."
    for temperature in (0.1, 1.9):
        agent = Agent(
            name="Assistant",
            instructions="You are a helpful assistant.",
            model=llm_model,
            model_settings=ModelSettings(temperature=temperature),
        )
        console.rule(f"temperature={temperature}")
        console.print(Runner.run_sync(agent, question).final_output)


def demo_tool_choice() -> None:
    question = "What's the area of a 5x3 rectangle?"
    for choice in ("auto", "required", "none"):
        agent = Agent(
            name=f"{choice} agent",
            instructions="You are a helpful assistant.",
            model=llm_model,
            tools=[calculate_area],
            model_settings=ModelSettings(tool_choice=choice),
        )
        console.rule(f"tool_choice={choice}")
        console.print(Runner.run_sync(agent, question).final_output)


def demo_max_tokens() -> None:
    brief_agent = Agent(
        name="Brief Assistant",
        instructions="You are a helpful assistant.",
        model=llm_model,
        model_settings=ModelSettings(temperature=0.2, max_tokens=100),
    )
    console.rule("max_tokens=100")
    console.print(Runner.run_sync(brief_agent, "Explain how neural networks learn.").final_output)


if __name__ == "__main__":
    demo_temperature()
    demo_tool_choice()
    demo_max_tokens()
