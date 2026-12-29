
"""General-purpose agent for reasoning and web search."""

from agno.agent import Agent

from app.config import Settings
from app.llm import build_model
from app.tools.registry import web_search_tool

NAME = "General Agent"

INSTRUCTIONS = [
    "You answer general questions, perform reasoning and handle external information.",
    "Do not perform arithmetic calculations.",
    "Do not estimate or calculate numerical results mentally.",
    "Arithmetic calculations must be handled by the Calculator Agent.",
    "Use search_web for recent or external facts.",
    "Clearly state that web-search results are mocked, not live.",
    "For internal company facts, rely only on findings supplied by the Retriever Agent.",
    "Never invent internal company facts.",
    "If internal document evidence is unavailable, clearly say that you cannot verify it.",
    "For ordinary general-knowledge questions, answer normally.",
    "Be accurate and concise.",
]


def build_general_agent(settings: Settings, trace) -> Agent:
    """Build the General Agent with request-specific tools."""

    return Agent(
        name=NAME,
        role="Handles general reasoning and external information.",
        model=build_model(settings),
        instructions=INSTRUCTIONS,
        tools=[
            web_search_tool(trace, NAME),
        ],
        tool_call_limit=4,
        retries=2,
        delay_between_retries=2,
        exponential_backoff=True,
        telemetry=False,
    )
