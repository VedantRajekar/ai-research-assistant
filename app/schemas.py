
"""Typed contracts passed between components."""
from typing import Literal

from pydantic import BaseModel, Field

AgentName = Literal["retriever", "general", "calculator"]


class Chunk(BaseModel):
    source: str
    heading: str
    text: str
    # Ranking heuristic (cosine + keyword boost), not a probability. None = direct lookup.
    score: float | None = None

    @property
    def citation(self) -> str:
        return f"{self.source} > {self.heading}"


class RouteDecision(BaseModel):
    intent: Literal["knowledge", "general", "calculation", "web", "hybrid"]
    agents: list[AgentName] = Field(min_length=1, max_length=3)
    reason: str
    method: Literal["rule", "llm", "fallback"] = "llm"


class ToolCall(BaseModel):
    agent: str
    tool: str
    args: dict
    result: dict


class Trace(BaseModel):
    """Everything that happened while answering one query."""
    query: str
    route: RouteDecision | None = None
    agents_used: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    chunks: list[Chunk] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    answer: str = ""
    llm_calls: int = 0
    seconds: float = 0.0

    def add_chunks(self, new: list[Chunk]) -> None:
        seen = {(c.source, c.text) for c in self.chunks}
        self.chunks += [c for c in new if (c.source, c.text) not in seen]

    def record(self, agent: str, tool: str, args: dict, result: dict) -> None:
        self.tool_calls.append(
            ToolCall(agent=agent, tool=tool, args=args, result=result)
        )
