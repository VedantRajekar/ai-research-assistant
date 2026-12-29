
"""Centralized OpenRouter model and Agno agent configuration."""

import httpx
import openai

from agno.agent import Agent
from agno.exceptions import ModelProviderError
from agno.models.openrouter import OpenRouter
from agno.run.base import RunStatus

from app.config import Settings
from app.schemas import Trace


class LLMError(RuntimeError):
    """Raised when an LLM request fails."""


def build_model(settings: Settings) -> OpenRouter:
    """Create the shared OpenRouter model configuration."""

    return OpenRouter(
        id=settings.model,
        api_key=settings.api_key or "missing",
        base_url=settings.base_url,
        temperature=0.1,
        max_tokens=2000,
    )


def build_agent(
    settings: Settings,
    name: str,
    instructions: list[str],
    tools: list | None = None,
) -> Agent:
    """Build a configured Agno agent."""

    return Agent(
        name=name,
        model=build_model(settings),
        instructions=instructions,
        tools=tools,
        tool_call_limit=4,
        retries=2,
        delay_between_retries=2,
        exponential_backoff=True,
        telemetry=False,
    )


def _handle_llm_exception(agent_name: str, error: Exception) -> LLMError:
    """Convert known provider and connection failures into LLMError."""

    return LLMError(
        f"{agent_name} failed: {type(error).__name__}: {error}"
    )


def run_agent(agent: Agent, prompt: str, trace: Trace) -> str:
    """Run an individual agent with centralized error handling."""

    trace.llm_calls += 1

    try:
        output = agent.run(prompt)

    except (
        ModelProviderError,
        openai.OpenAIError,
        httpx.HTTPError,
        ConnectionError,
        TimeoutError,
    ) as error:
        raise _handle_llm_exception(agent.name, error) from error

    status = getattr(output, "status", None)

    if status == RunStatus.error:
        raise LLMError(
            f"{agent.name} failed: {output.content or 'unknown model error'}"
        )

    if not output.content:
        raise LLMError(f"{agent.name} returned an empty response.")

    return str(output.content).strip()


def run_team(
    team,
    prompt: str,
    trace: Trace,
    user_id: str | None = None,
    session_id: str | None = None,
):
    """Run an Agno Team with user identity and session persistence."""

    trace.llm_calls += 1

    try:
        output = team.run(
            prompt,
            user_id=user_id,
            session_id=session_id,
        )

    except (
        ModelProviderError,
        openai.OpenAIError,
        httpx.HTTPError,
        ConnectionError,
        TimeoutError,
    ) as error:
        raise _handle_llm_exception("Agno Team", error) from error

    status = getattr(output, "status", None)

    if status == RunStatus.error:
        raise LLMError(
            f"Agno Team failed: {output.content or 'unknown model error'}"
        )

    if not output.content:
        raise LLMError("Agno Team returned an empty response.")

    return output
