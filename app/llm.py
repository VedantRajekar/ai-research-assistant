"""The only place that knows about the LLM provider."""
import httpx
import openai
from agno.agent import Agent
from agno.exceptions import ModelProviderError
from agno.models.openrouter import OpenRouter
from agno.run.base import RunStatus

from app.config import Settings
from app.schemas import Trace


class LLMError(RuntimeError):
    pass


def build_agent(settings: Settings, name: str, instructions: list[str], tools: list | None = None) -> Agent:
    return Agent(
        name=name,
        model=OpenRouter(id=settings.model, api_key=settings.api_key or "missing",
                         base_url=settings.base_url, temperature=0.1, max_tokens=2000),
        instructions=instructions, tools=tools, tool_call_limit=4,
        retries=2, delay_between_retries=2, exponential_backoff=True,  # free tier returns 429s
        telemetry=False,
    )


def run_agent(agent: Agent, prompt: str, trace: Trace) -> str:
    trace.llm_calls += 1  # agent runs, not the extra round trips tool calls cause
    try:
        output = agent.run(prompt)
    except (ModelProviderError, openai.OpenAIError, httpx.HTTPError, ConnectionError, TimeoutError) as error:
        raise LLMError(f"{agent.name} failed: {error}") from error
    if output.status == RunStatus.error or not output.content:
        raise LLMError(f"{agent.name} failed: {output.content or 'empty response'}")
    return str(output.content).strip()
