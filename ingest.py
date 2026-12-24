"""Index the knowledge folder. --probe "question" shows retrieval scores without an LLM."""
import sys

from app.config import Settings
from app.rag.store import KnowledgeBase

kb = KnowledgeBase(Settings())
print(kb.ingest())
if len(sys.argv) > 2 and sys.argv[1] == "--probe":
    hits = kb.search(sys.argv[2])
    if not hits:
        print("No relevant chunks (below the score threshold).")
    for chunk in hits:
        print(f"{chunk.score}  {chunk.citation}\n  {chunk.text[:150]}")
