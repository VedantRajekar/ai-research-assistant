
"""Centralized application settings, configurable through environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str):
    """Read an environment variable when Settings is instantiated."""
    return field(default_factory=lambda: os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    """Application configuration."""

    api_key: str = _env("OPENROUTER_API_KEY", "")

    base_url: str = _env(
        "OPENROUTER_BASE_URL",
        "https://openrouter.ai/api/v1",
    )

    model: str = _env(
        "OPENROUTER_MODEL",
        "google/gemma-4-31b-it:free",
    )

    embedder: str = _env("EMBEDDER", "fastembed")

    db_path: str = _env(
        "DB_PATH",
        str(ROOT / "knowledge.duckdb"),
    )

    memory_db_path: str = _env(
        "MEMORY_DB_PATH",
        str(ROOT / "memory.db"),
    )

    knowledge_dir: str = _env(
        "KNOWLEDGE_DIR",
        str(ROOT / "data" / "knowledge"),
    )

    trace_file: str = _env(
        "TRACE_FILE",
        str(ROOT / "logs" / "traces.jsonl"),
    )

    top_k: int = 4
    relative_margin: float = 0.12

    def __post_init__(self) -> None:
        if self.embedder not in {"fastembed", "hash"}:
            raise ValueError("EMBEDDER must be either 'fastembed' or 'hash'.")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not 0 <= self.relative_margin <= 1:
            raise ValueError("relative_margin must be between 0 and 1.")
        if not self.base_url.strip():
            raise ValueError("OPENROUTER_BASE_URL cannot be empty.")
        if not self.model.strip():
            raise ValueError("OPENROUTER_MODEL cannot be empty.")

    @property
    def min_score(self) -> float:
        default = "0.55" if self.embedder == "fastembed" else "0.15"
        value = float(os.getenv("MIN_SCORE", default))
        if not 0 <= value <= 1:
            raise ValueError("MIN_SCORE must be between 0 and 1.")
        return value
