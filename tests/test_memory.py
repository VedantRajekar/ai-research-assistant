
"""Offline tests for Agno persistent memory configuration."""

from agno.db.base import UserMemory
from agno.memory import MemoryManager

from app.agents.coordinator import Coordinator
from app.config import Settings


def test_agno_team_memory_configuration(tmp_path):
    """Verify that the Agno Team uses the configured SQLite memory database."""

    settings = Settings(
        api_key="test",
        embedder="hash",
        db_path=str(tmp_path / "knowledge.duckdb"),
        memory_db_path=str(tmp_path / "memory.db"),
        trace_file=str(tmp_path / "traces.jsonl"),
    )

    coordinator = Coordinator(settings)

    try:
        from app.schemas import Trace

        team = coordinator._build_team(Trace(query="memory test"))

        assert team.db is coordinator.memory_db
        assert team.update_memory_on_run is True
        assert team.enable_agentic_memory is False
        assert team.add_memories_to_context is True

        team.initialize_team()

        assert isinstance(team.memory_manager, MemoryManager)
        assert team.memory_manager.db is coordinator.memory_db

    finally:
        coordinator.close()


def test_agno_sqlite_memory_persistence(tmp_path):
    """Verify that Agno can save and retrieve user memories from SQLite."""

    from agno.db.sqlite import SqliteDb

    database = SqliteDb(
        db_file=str(tmp_path / "memory.db"),
    )

    try:
        memory = UserMemory(
            memory="The user prefers concise technical explanations.",
            user_id="test-user",
        )

        database.upsert_memories(
            memories=[memory],
        )

        memories = database.get_user_memories(
            user_id="test-user",
        )

        assert len(memories) == 1
        assert memories[0].memory == (
            "The user prefers concise technical explanations."
        )

    finally:
        if database.db_engine:
            database.db_engine.dispose()
