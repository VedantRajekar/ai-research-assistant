"""Mocked web search. Swap the body for a real API without changing the contract."""
import json

from app.config import ROOT
from app.rag.embedder import tokens


def web_search(query: str) -> dict:
    entries = json.loads((ROOT / "data" / "mock_search.json").read_text())
    words = set(tokens(query))
    hits = [e for e in entries if words & set(e["keywords"])]
    return {"ok": True, "mocked": True, "query": query,
            "results": [{"title": e["title"], "snippet": e["snippet"]} for e in hits[:3]]}
