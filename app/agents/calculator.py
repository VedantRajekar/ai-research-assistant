
"""Dedicated Calculator Agent for reliable arithmetic execution."""

from agno.agent import Agent

from app.config import Settings
from app.llm import build_model
from app.tools.registry import calculator_tool

NAME = "Calculator Agent"

INSTRUCTIONS = [
    "You are a dedicated calculator agent.",
    "You MUST use the calculator tool for every arithmetic calculation.",
    "Never calculate mentally or estimate arithmetic results.",
    "Convert the user's calculation into a valid arithmetic expression.",
    "Call the calculator tool and use its returned value.",
    "If the tool returns an error, explain the error clearly.",
    "Show the expression and the final result.",
    "Do not answer unrelated questions.",
]


def build_calculator_agent(settings: Settings, trace) -> Agent:
    """Build an agent that must use the calculator tool."""

    return Agent(
        name=NAME,
        role="Performs arithmetic using the calculator tool.",
        model=build_model(settings),
        instructions=INSTRUCTIONS,
        tools=[calculator_tool(trace, NAME)],
        tool_choice="required",
        tool_call_limit=2,
        retries=2,
        delay_between_retries=2,
        exponential_backoff=True,
        telemetry=False,
    )
