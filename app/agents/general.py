"""General Agent: reasoning, calculation and external lookup. No document access."""
from app.config import Settings
from app.llm import build_agent, run_agent
from app.schemas import Trace
from app.tools.registry import calculator_tool, web_search_tool

NAME = "General Agent"
INSTRUCTIONS = [
    "You answer general questions and do reasoning.",
    "Use calculator for every arithmetic step; never compute in your head.",
    "Use search_web for recent or external facts, and say that its results are mocked.",
    "If document findings are provided, use them as the only source for internal facts "
    "and preserve their citations.",
    "If a question asks about internal company documents, policies, or product specifications "
    "and no document findings are provided, do not guess. Say that you cannot verify the "
    "answer from the available documents.",
    "For ordinary general-knowledge questions, answer normally.",
    "Never invent internal company facts. Be concise.",
]


def run(query: str, settings: Settings, trace: Trace, findings: str = "") -> str:
    trace.agents_used.append(NAME)
    tools = [calculator_tool(trace, NAME), web_search_tool(trace, NAME)]
    prompt = f"Document findings:\n{findings}\n\nQuestion: {query}" if findings else query
    return run_agent(build_agent(settings, NAME, INSTRUCTIONS, tools), prompt, trace)
