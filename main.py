
"""CLI entry point for the AI Research Assistant.

Usage:
    python main.py
    python main.py "Explain recursion"
"""

import sys

from app.agents.coordinator import Coordinator
from app.schemas import Trace


def show(trace: Trace) -> None:
    """Display the assistant's answer and execution details."""

    print(f"\n=== ANSWER ===\n{trace.answer}")

    print(
        f"\n=== HANDLED BY ===\n"
        f"{' -> '.join(trace.agents_used) or 'Coordinator'}"
    )

    if trace.route:
        print(
            f"Intent: {trace.route.intent} "
            f"({trace.route.method}): {trace.route.reason}"
        )

    if trace.tool_calls:
        print("\n=== TOOL CALLS ===")

        for call in trace.tool_calls:
            if "matches" in call.result:
                shown = f"{len(call.result['matches'])} chunks"
            else:
                shown = call.result

            print(
                f"{call.agent}: {call.tool}({call.args}) "
                f"-> {str(shown)[:200]}"
            )

    print("\n=== RETRIEVED CONTEXT ===")

    if not trace.chunks:
        print("(none: no relevant chunks retrieved or RAG not used)")

    for index, chunk in enumerate(trace.chunks, 1):
        score = (
            "direct lookup"
            if chunk.score is None
            else f"relevance={chunk.score}"
        )

        print(
            f"\n[{index}] {chunk.citation}  {score}\n"
            f"{chunk.text}"
        )

    for note in trace.notes:
        print(f"\nNote: {note}")

    print(f"\n({trace.seconds}s, {trace.llm_calls} tracked Team runs)")


def main() -> None:
    """Start the command-line assistant."""

    coordinator = Coordinator()

    try:
        if not coordinator.settings.api_key:
            print(
                "Warning: OPENROUTER_API_KEY is not configured. "
                "LLM-powered requests will not work."
            )

        if len(sys.argv) > 1:
            query = " ".join(sys.argv[1:])
            trace = coordinator.ask(query)
            show(trace)
            return

        print("AI Research Assistant. Type 'exit' to quit.")

        while True:
            try:
                query = input("\n> ").strip()

            except (EOFError, KeyboardInterrupt):
                print("\nExiting AI Research Assistant.")
                break

            if query.lower() in {"exit", "quit"}:
                print("Exiting AI Research Assistant.")
                break

            if query:
                trace = coordinator.ask(query)
                show(trace)

    finally:
        coordinator.close()


if __name__ == "__main__":
    main()
