"""Coordinator: classify, plan which agents run, hand results between them."""
import json
import re
import time

from pydantic import ValidationError

from app.agents import general, retriever
from app.config import Settings
from app.llm import LLMError, build_agent, run_agent
from app.rag.store import KnowledgeBase
from app.schemas import RouteDecision, Trace
from app.tools.calculator import calculate
from app.tracing import write_trace

ROUTER_INSTRUCTIONS = [
    "You are a query router. You never answer the question.",
    'Reply with JSON only: {"intent": "...", "agents": [...], "reason": "one sentence"}',
    "intent=knowledge, agents=[retriever]: answerable from the listed documents.",
    "intent=general, agents=[general]: common knowledge, writing or reasoning.",
    "intent=calculation, agents=[general]: arithmetic not needing documents.",
    "intent=web, agents=[general]: recent or external information.",
    "intent=hybrid, agents=[retriever, general]: needs a document fact AND then "
    "calculation, comparison or outside knowledge.",
    "Do not choose retriever unless the documents are plausibly relevant.",
]
ARITHMETIC = re.compile(r"^\s*(?:(?:what is|what's|calculate|compute)\s+)?([\d\s.+\-*/^()%]+?)\s*[=?]*\s*$", re.I)


def rule_route(query: str) -> str | None:
    """Return the expression when the query is pure arithmetic (no LLM needed)."""
    match = ARITHMETIC.match(query)
    if match and re.search(r"[\d)]\s*[+\-*/^%]\s*[\d(]", match.group(1)):
        return match.group(1)
    return None


def parse_route(reply: str) -> RouteDecision:
    """Free models often wrap JSON in prose, so extract then validate."""
    match = re.search(r"\{.*\}", reply, re.S)
    data = json.loads(match.group(0) if match else reply)
    decision = RouteDecision(**{**data, "method": "llm"})
    # The plan must agree with the intent; the intent wins.
    plan = {"knowledge": ["retriever"], "hybrid": ["retriever", "general"]}
    return decision.model_copy(update={"agents": plan.get(decision.intent, ["general"])})


class Coordinator:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.kb = KnowledgeBase(self.settings)
        self.kb.ingest()

    
    def classify(self, query: str, trace: Trace) -> RouteDecision:
        catalog = "\n".join(
            f"- {d}: {', '.join(h)}"
            for d, h in self.kb.catalog().items()
        )
        router = build_agent(self.settings, "Coordinator", ROUTER_INSTRUCTIONS)

        try:
            decision = parse_route(
                run_agent(
                    router,
                    f"Documents:\n{catalog}\n\nQuery: {query}",
                    trace,
                )
            )

            # Preserve explicit web, calculation, knowledge and hybrid decisions.
            if decision.intent != "general":
                return decision

            # Check whether a general-routed query strongly matches a document.
            hits = self.kb.search(query)

            if hits and hits[0].score is not None and hits[0].score >= 0.70:
                trace.notes.append(
                    f"Routing guard: strong document match ({hits[0].score}); "
                    "overrode general route with knowledge."
                )
                return RouteDecision(
                    intent="knowledge",
                    agents=["retriever"],
                    reason="Strong match found in the internal knowledge base.",
                    method="fallback",
                )

            return decision

        except (LLMError, ValueError, TypeError, ValidationError) as error:
            trace.notes.append(f"Router fallback: {type(error).__name__}")
            found = bool(self.kb.search(query))

            return RouteDecision(
                intent="knowledge" if found else "general",
                agents=["retriever" if found else "general"],
                reason="Router unavailable; decided by retrieval relevance.",
                method="fallback",
            )


    def ask(self, query: str) -> Trace:
        trace, start = Trace(query=query), time.perf_counter()
        try:
            self._handle(query, trace)
        except LLMError as error:
            trace.answer = f"The model request failed. {error}"
            if trace.route and "retriever" in trace.route.agents and not trace.chunks:
                trace.add_chunks(self.kb.search(query))  # local, needs no LLM
        if any(c.tool == "search_web" for c in trace.tool_calls):
            trace.answer += "\n\n[Web search is MOCKED: placeholder data, not live results.]"
        trace.seconds = round(time.perf_counter() - start, 2)
        write_trace(trace, self.settings.trace_file)
        return trace

    def _handle(self, query: str, trace: Trace) -> None:
        if expression := rule_route(query):
            trace.route = RouteDecision(intent="calculation", agents=["general"], method="rule",
                                        reason="Pure arithmetic: calculator called without an LLM.")
            result = calculate(expression)
            trace.agents_used.append(general.NAME)
            trace.record(general.NAME, "calculator", {"expression": expression}, result)
            trace.answer = f"{expression} = {result['value']}" if result["ok"] else result["error"]
            return

        trace.route = self.classify(query, trace)
        if "retriever" not in trace.route.agents:
            trace.answer = general.run(query, self.settings, trace)
            return

        findings = retriever.run(query, self.settings, self.kb, trace)
        if findings.startswith("NOT_FOUND"):
            trace.notes.append("Nothing relevant in the documents; handed over to General Agent.")
            trace.answer = general.run(
                query, self.settings, trace,
                "No relevant information was found. Say so before anything else.")
        elif "general" in trace.route.agents:
            trace.answer = general.run(query, self.settings, trace, findings)
        else:
            trace.answer = findings  # no extra synthesis call needed
