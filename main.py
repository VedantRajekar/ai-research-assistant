"""CLI: python main.py  |  python main.py "question"  """
import sys

from app.agents.coordinator import Coordinator
from app.schemas import Trace


def show(t: Trace) -> None:
    print(f"\n=== ANSWER ===\n{t.answer}")
    print(f"\n=== HANDLED BY ===\n{' -> '.join(t.agents_used) or 'Coordinator'}")
    if t.route:
        print(f"Intent: {t.route.intent} ({t.route.method}): {t.route.reason}")
    if t.tool_calls:
        print("\n=== TOOL CALLS ===")
        for c in t.tool_calls:
            shown = f"{len(c.result['matches'])} chunks" if "matches" in c.result else c.result
            print(f"{c.agent}: {c.tool}({c.args}) -> {str(shown)[:200]}")
    print("\n=== RETRIEVED CONTEXT ===")
    if not t.chunks:
        print("(none: no relevant chunks retrieved or RAG not used)")
    for i, c in enumerate(t.chunks, 1):
        score = "direct lookup" if c.score is None else f"relevance={c.score}"
        print(f"\n[{i}] {c.citation}  {score}\n{c.text}")
    for note in t.notes:
        print(f"\nNote: {note}")
    print(f"\n({t.seconds}s, {t.llm_calls} agent runs)")


def main() -> None:
    coordinator = Coordinator()
    if not coordinator.settings.api_key:
        print("Warning: OPENROUTER_API_KEY is not set; only pure arithmetic will work.")
    if len(sys.argv) > 1:
        show(coordinator.ask(" ".join(sys.argv[1:])))
        return
    print("AI Research Assistant. Type 'exit' to quit.")
    while True:
        try:
            query = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in {"exit", "quit"}:
            break
        if query:
            show(coordinator.ask(query))


if __name__ == "__main__":
    main()
