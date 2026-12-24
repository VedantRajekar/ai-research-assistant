import pytest

from app.agents.coordinator import Coordinator, rule_route
from app.config import Settings
from app.llm import run_agent
from app.schemas import Trace
from app.tools.calculator import calculate
from tests import fake_llm


def make(tmp_path, **behaviour):
    server, url = fake_llm.start(**behaviour)
    return server, Coordinator(Settings(api_key="test", base_url=url, embedder="hash",
                                        db_path=str(tmp_path / "t.duckdb"),
                                        trace_file=str(tmp_path / "t.jsonl")))


@pytest.fixture
def assistant(tmp_path):
    server, coordinator = make(tmp_path)
    yield coordinator
    server.shutdown()


def test_calculator_is_safe():
    assert calculate("2^3 + 1")["value"] == 9
    assert not calculate("__import__('os')")["ok"]
    assert not calculate("1/0")["ok"]


def test_rule_route():
    assert rule_route("What is 4 * 5?") == "4 * 5"
    assert rule_route("What is the refund policy?") is None
    assert rule_route("2026") is None


def test_ingest_is_incremental(assistant):
    assert assistant.kb.ingest()["added"] == []


def test_math_uses_no_llm(assistant):
    trace = assistant.ask("12 * 12")
    assert "144" in trace.answer and trace.llm_calls == 0 and not trace.chunks


def test_knowledge_route_retrieves(assistant):
    trace = assistant.ask("What is the refund policy for annual subscriptions?")
    assert trace.agents_used == ["Retriever Agent"]
    assert trace.chunks[0].source == "pricing_and_refunds.md"


def test_general_route_skips_rag(assistant):
    trace = assistant.ask("Explain recursion")
    assert trace.agents_used == ["General Agent"] and not trace.chunks


def test_hybrid_route_chains_agents(assistant):
    trace = assistant.ask("What do 12 Team plan users pay per month?")
    assert trace.agents_used == ["Retriever Agent", "General Agent"]
    assert [c.tool for c in trace.tool_calls] == ["search_knowledge_base", "calculator"]


def test_guardrail_when_model_skips_tools(tmp_path):
    server, coordinator = make(tmp_path, skip_tools=True)
    trace = coordinator.ask("What is the refund policy for annual subscriptions?")
    server.shutdown()
    assert trace.chunks and any("retried" in n for n in trace.notes)


def test_retries_after_a_poor_search_query(tmp_path):
    server, coordinator = make(tmp_path, bad_query=True)
    trace = coordinator.ask("What is the refund policy for annual subscriptions?")
    server.shutdown()
    assert trace.chunks and len(trace.tool_calls) == 2


def test_network_failure_keeps_evidence(tmp_path):
    coordinator = Coordinator(Settings(api_key="test", base_url="http://127.0.0.1:1/v1", embedder="hash",
                                       db_path=str(tmp_path / "t.duckdb"),
                                       trace_file=str(tmp_path / "t.jsonl")))
    trace = coordinator.ask("What is the refund policy for annual subscriptions?")
    assert trace.route.method == "fallback" and "failed" in trace.answer and trace.chunks


def test_programming_errors_are_not_swallowed(assistant):
    class Broken:
        name = "broken"
        def run(self, prompt):
            raise KeyError("bug")
    with pytest.raises(KeyError):
        run_agent(Broken(), "x", Trace(query="x"))


def test_mocked_search_is_labelled(assistant, monkeypatch):
    def fake_general(query, settings, trace, findings=""):
        trace.record("General Agent", "search_web", {"query": query}, {"mocked": True})
        return "result"
    monkeypatch.setattr("app.agents.general.run", fake_general)
    assert "MOCKED" in assistant.ask("Explain DuckDB").answer
