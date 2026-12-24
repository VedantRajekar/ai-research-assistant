"""python evaluate.py (uses the LLM)  |  python evaluate.py --retrieval-only (no LLM)"""
import json
import sys

from app.agents.coordinator import Coordinator
from app.config import ROOT


def checks(case: dict, t) -> dict:
    result = {"intent": t.route is not None and t.route.intent == case["intent"],
              "answer": case["contains"].lower() in t.answer.lower().replace(",", "")}
    if "source" in case:
        result["retrieval"] = any(c.source == case["source"] for c in t.chunks)
    else:
        result["no_needless_rag"] = not t.chunks
    if "tool" in case:
        result["tool"] = any(c.tool == case["tool"] for c in t.tool_calls)
    return result


def main() -> None:
    cases = json.loads((ROOT / "eval" / "dataset.json").read_text())
    coordinator = Coordinator()
    totals: dict[str, list[bool]] = {}
    precision: list[float] = []
    for case in cases:
        if "--retrieval-only" in sys.argv:
            if case["intent"] in ("calculation", "web"):
                continue
            hits = coordinator.kb.search(case["query"])
            if "source" in case:
                relevant = [c for c in hits if c.source == case["source"]]
                result = {"retrieval": bool(relevant)}
                precision.append(len(relevant) / len(hits) if hits else 0.0)
            else:
                result = {"no_noise": not hits}
        else:
            result = checks(case, coordinator.ask(case["query"]))
        print(("PASS" if all(result.values()) else "FAIL"), case["query"], result)
        for name, ok in result.items():
            totals.setdefault(name, []).append(ok)
    print("\n" + "\n".join(f"{n}: {sum(v)}/{len(v)}" for n, v in totals.items()))
    if precision:
        print(f"mean source-level precision: {sum(precision) / len(precision):.2f}")


if __name__ == "__main__":
    main()
