"""Append one JSON line per query."""
from pathlib import Path

from app.schemas import Trace


def write_trace(trace: Trace, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(trace.model_dump_json() + "\n")
