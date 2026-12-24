"""All tunables in one place, overridable through environment variables."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    api_key: str = _env("OPENROUTER_API_KEY", "")
    base_url: str = _env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    model: str = _env("OPENROUTER_MODEL", "openrouter/free")
    embedder: str = _env("EMBEDDER", "fastembed")  # "fastembed" or "hash" (offline tests)
    db_path: str = _env("DB_PATH", str(ROOT / "knowledge.duckdb"))
    knowledge_dir: str = _env("KNOWLEDGE_DIR", str(ROOT / "data" / "knowledge"))
    trace_file: str = _env("TRACE_FILE", str(ROOT / "logs" / "traces.jsonl"))
    top_k: int = 4
    # Chunks scoring this far below the best hit are dropped as noise.
    relative_margin: float = 0.12

    @property
    def min_score(self) -> float:
        """Cosine floor. It depends on the embedder's score distribution."""
        default = "0.55" if self.embedder == "fastembed" else "0.15"
        return float(os.getenv("MIN_SCORE", default))
