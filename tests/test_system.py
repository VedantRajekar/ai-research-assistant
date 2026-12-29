
"""Offline tests for the Agno-based AI Research Assistant."""

from types import SimpleNamespace

import pytest

from app.agents.coordinator import Coordinator
from app.config import Settings
from app.llm import run_agent
from app.schemas import Chunk, Trace
from app.tools.calculator import calculate
from app.tools.web_search import web_search


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def assistant(tmp_path):
    """Create an assistant with isolated DuckDB and SQLite databases."""

    settings = Settings(
        api_key="test",
        embedder="hash",
        db_path=str(tmp_path / "test.duckdb"),
        memory_db_path=str(tmp_path / "memory.db"),
        trace_file=str(tmp_path / "traces.jsonl"),
    )

    coordinator = Coordinator(settings)

    yield coordinator

    coordinator.close()


# --------------------------------------------------
# Fake Agno Team
# --------------------------------------------------

class FakeTeam:
    """Simulate an Agno Team without making model requests."""

    def __init__(self, trace, content, agents, actions=None):
        self.trace = trace
        self.content = content
        self.agents = agents
        self.actions = actions or []

    def run(self, query, user_id=None, session_id=None):
        """Match the identity arguments accepted by Agno Team.run()."""

        for action in self.actions:
            action(self.trace, query)

        responses = [
            SimpleNamespace(agent_name=name)
            for name in self.agents
        ]

        return SimpleNamespace(
            content=self.content,
            member_responses=responses,
        )


def install_fake_team(
    coordinator,
    monkeypatch,
    content="Test answer",
    agents=None,
    actions=None,
):
    """Replace the real Team with a deterministic offline version."""

    agents = agents or []

    def build_team(trace):
        return FakeTeam(
            trace=trace,
            content=content,
            agents=agents,
            actions=actions,
        )

    monkeypatch.setattr(
        coordinator,
        "_build_team",
        build_team,
    )


# --------------------------------------------------
# Calculator tests
# --------------------------------------------------

def test_calculator_addition():
    result = calculate("10 + 20")

    assert result["ok"] is True
    assert result["value"] == 30


def test_calculator_percentage():
    result = calculate("12000 - (12000 * 0.15)")

    assert result["ok"] is True
    assert result["value"] == 10200


def test_calculator_power():
    result = calculate("2^3 + 1")

    assert result["ok"] is True
    assert result["value"] == 9


def test_calculator_sqrt():
    result = calculate("sqrt(144)")

    assert result["ok"] is True
    assert result["value"] == 12


def test_calculator_blocks_unsafe_code():
    result = calculate("__import__('os')")

    assert result["ok"] is False


def test_calculator_handles_division_by_zero():
    result = calculate("1/0")

    assert result["ok"] is False


def test_calculator_rejects_long_expression():
    result = calculate("1" * 201)

    assert result["ok"] is False


# --------------------------------------------------
# Knowledge-base tests
# --------------------------------------------------

def test_ingestion_is_incremental(assistant):
    """Running ingestion twice should not re-add unchanged documents."""

    report = assistant.kb.ingest()

    assert report["added"] == []
    assert len(report["unchanged"]) > 0


def test_knowledge_base_catalog_is_available(assistant):
    catalog = assistant.kb.catalog()

    assert isinstance(catalog, dict)
    assert len(catalog) > 0


def test_knowledge_base_section_lookup(assistant):
    catalog = assistant.kb.catalog()

    assert catalog

    document = next(iter(catalog))
    heading = catalog[document][0].split(": ", 1)[0]

    section = assistant.kb.section(document, heading)

    assert isinstance(section, str)
    assert section.strip()


# --------------------------------------------------
# Coordinator tests
# --------------------------------------------------

def test_general_route(assistant, monkeypatch):
    install_fake_team(
        assistant,
        monkeypatch,
        content="Recursion is a function calling itself.",
        agents=["General Agent"],
    )

    trace = assistant.ask("Explain recursion.")

    assert trace.answer == "Recursion is a function calling itself."
    assert trace.agents_used == ["General Agent"]
    assert trace.route.intent == "general"
    assert trace.route.agents == ["general"]


def test_knowledge_route(assistant, monkeypatch):
    def retrieve(trace, query):
        trace.record(
            "Retriever Agent",
            "search_knowledge_base",
            {"query": query},
            {"ok": True},
        )

        trace.add_chunks([
            Chunk(
                source="pricing_and_refunds.md",
                heading="Refund Policy",
                text="Annual subscriptions are eligible within 30 days.",
            )
        ])

    install_fake_team(
        assistant,
        monkeypatch,
        content=(
            "Annual subscriptions are eligible for refunds "
            "within 30 days. [pricing_and_refunds.md > Refund Policy]"
        ),
        agents=["Retriever Agent"],
        actions=[retrieve],
    )

    trace = assistant.ask("What is the refund policy?")

    assert trace.route.intent == "knowledge"
    assert trace.agents_used == ["Retriever Agent"]
    assert trace.route.agents == ["retriever"]
    assert len(trace.chunks) == 1
    assert trace.chunks[0].source == "pricing_and_refunds.md"


def test_calculation_route(assistant, monkeypatch):
    def calculate_action(trace, query):
        result = calculate("12 * 12")

        trace.record(
            "Calculator Agent",
            "calculator",
            {"expression": "12 * 12"},
            result,
        )

    install_fake_team(
        assistant,
        monkeypatch,
        content="12 multiplied by 12 equals 144.",
        agents=["Calculator Agent"],
        actions=[calculate_action],
    )

    trace = assistant.ask("Calculate 12 multiplied by 12.")

    assert trace.route.intent == "calculation"
    assert trace.agents_used == ["Calculator Agent"]
    assert trace.route.agents == ["calculator"]
    assert trace.tool_calls[0].tool == "calculator"
    assert trace.tool_calls[0].result["value"] == 144


def test_hybrid_route(assistant, monkeypatch):
    def retrieve(trace, query):
        trace.record(
            "Retriever Agent",
            "search_knowledge_base",
            {"query": query},
            {"ok": True},
        )

        trace.add_chunks([
            Chunk(
                source="pricing_and_refunds.md",
                heading="Team Plan",
                text="The monthly Team plan costs 899 per user.",
            )
        ])

    def calculate_action(trace, query):
        result = calculate("12 * 899")

        trace.record(
            "Calculator Agent",
            "calculator",
            {"expression": "12 * 899"},
            result,
        )

    install_fake_team(
        assistant,
        monkeypatch,
        content="12 users pay 10788 per month.",
        agents=["Retriever Agent", "Calculator Agent"],
        actions=[retrieve, calculate_action],
    )

    trace = assistant.ask(
        "What do 12 Team plan users pay per month?"
    )

    assert trace.route.intent == "hybrid"
    assert trace.agents_used == [
        "Retriever Agent",
        "Calculator Agent",
    ]
    assert trace.route.agents == ["retriever", "calculator"]

    assert [
        call.tool for call in trace.tool_calls
    ] == [
        "search_knowledge_base",
        "calculator",
    ]

    assert trace.tool_calls[1].result["value"] == 10788


# --------------------------------------------------
# Web search tests
# --------------------------------------------------

def test_web_search_returns_mocked_results():
    result = web_search("python")

    assert result["ok"] is True
    assert result["mocked"] is True
    assert isinstance(result["results"], list)


def test_mocked_search_is_labelled(assistant, monkeypatch):
    def search_action(trace, query):
        result = {
            "ok": True,
            "mocked": True,
            "query": query,
            "results": [],
        }

        trace.record(
            "General Agent",
            "search_web",
            {"query": query},
            result,
        )

    install_fake_team(
        assistant,
        monkeypatch,
        content="Here are the search findings.",
        agents=["General Agent"],
        actions=[search_action],
    )

    trace = assistant.ask("Find recent information about Python.")

    assert "MOCKED" in trace.answer
    assert trace.route.intent == "web"
    assert trace.route.agents == ["general"]


# --------------------------------------------------
# Error-handling tests
# --------------------------------------------------

def test_empty_team_response_is_handled(assistant, monkeypatch):
    install_fake_team(
        assistant,
        monkeypatch,
        content="",
    )

    trace = assistant.ask("Explain recursion.")

    assert "empty response" in trace.answer.lower()


def test_programming_errors_are_not_swallowed():
    class BrokenAgent:
        name = "Broken Agent"

        def run(self, prompt):
            raise KeyError("Programming error")

    with pytest.raises(KeyError):
        run_agent(
            BrokenAgent(),
            "Test prompt",
            Trace(query="Test prompt"),
        )


# --------------------------------------------------
# Trace tests
# --------------------------------------------------

def test_trace_file_is_created(assistant, monkeypatch):
    install_fake_team(
        assistant,
        monkeypatch,
        content="Test answer",
        agents=["General Agent"],
    )

    assistant.ask("Explain recursion.")

    trace_path = assistant.settings.trace_file

    with open(trace_path, "r", encoding="utf-8") as file:
        content = file.read()

    assert content.strip()
    assert "Test answer" in content


def test_trace_records_execution_time(assistant, monkeypatch):
    install_fake_team(
        assistant,
        monkeypatch,
        content="Test answer",
        agents=["General Agent"],
    )

    trace = assistant.ask("Explain recursion.")

    assert trace.seconds >= 0
