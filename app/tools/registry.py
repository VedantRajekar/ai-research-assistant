"""Wrap tools for one request, so every call is typed and traced."""
import json

from app.rag.store import KnowledgeBase
from app.schemas import Chunk, Trace
from app.tools.calculator import calculate
from app.tools.web_search import web_search


def _done(trace: Trace, agent: str, tool: str, args: dict, result: dict) -> str:
    trace.record(agent, tool, args, result)
    return json.dumps(result)


def calculator_tool(trace: Trace, agent: str):
    def calculator(expression: str) -> str:
        """Evaluate arithmetic exactly.

        Args:
            expression: e.g. "1200 * 0.85" or "sqrt(144) + 2^3".
        """
        return _done(trace, agent, "calculator", {"expression": expression}, calculate(expression))
    return calculator


def web_search_tool(trace: Trace, agent: str):
    def search_web(query: str) -> str:
        """Look up recent or external information (mocked results).

        Args:
            query: short search phrase.
        """
        return _done(trace, agent, "search_web", {"query": query}, web_search(query))
    return search_web


def knowledge_tools(trace: Trace, kb: KnowledgeBase, agent: str):
    def search_knowledge_base(query: str) -> str:
        """Semantic search over the internal documents.

        Args:
            query: focused, self-contained search query.
        """
        chunks = kb.search(query)
        trace.add_chunks(chunks)
        result = {"ok": True, "matches": [c.model_dump() for c in chunks]}
        return _done(trace, agent, "search_knowledge_base", {"query": query}, result)

    def lookup_section(document: str, heading: str) -> str:
        """Read one full section of a document by name (document lookup).

        Args:
            document: file name from the catalog.
            heading: section heading from the catalog.
        """
        text = kb.section(document, heading)
        if text:
            trace.add_chunks([Chunk(source=document, heading=heading, text=text)])
        result = {"ok": bool(text), "text": text, "error": None if text else "section not found"}
        return _done(trace, agent, "lookup_section", {"document": document, "heading": heading}, result)

    return [search_knowledge_base, lookup_section]
