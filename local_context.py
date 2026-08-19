"""
Part 7 — local context: data your tools see and the LLM doesn't.

A plain Python object (UserInfo) is handed to Runner.run(context=...). The
SDK wraps it in a RunContextWrapper that every tool in the run receives as
its first argument. The wrapper parameter is stripped out of the schema sent
to the LLM, so the model can call these tools with zero arguments and never
sees — or invents — the user's identity. Compare fetch_user_age's empty
params_json_schema below with tool_use.py's get_weather, whose `city` param
*is* in the schema because the model is meant to supply it.
"""

import asyncio
import os
import sys
from dataclasses import dataclass

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, Runner, RunContextWrapper, function_tool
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


@dataclass
class UserInfo:
    name: str
    uid: int
    location: str = "Pakistan"


@function_tool
async def fetch_user_age(wrapper: RunContextWrapper[UserInfo]) -> str:
    """Returns the age of the user."""
    return f"User {wrapper.context.name} is 47 years old"


@function_tool
async def fetch_user_location(wrapper: RunContextWrapper[UserInfo]) -> str:
    """Returns the location of the user."""
    return f"User {wrapper.context.name} is from {wrapper.context.location}"


async def main() -> None:
    console.print("fetch_user_age params_json_schema:", fetch_user_age.params_json_schema)

    user_info = UserInfo(name="Ali", uid=123)

    agent = Agent[UserInfo](
        name="Assistant",
        model=llm_model,
        tools=[fetch_user_age, fetch_user_location],
    )

    result = await Runner.run(
        starting_agent=agent,
        input="What is the age of the user, and where are they from?",
        context=user_info,
    )
    console.print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
