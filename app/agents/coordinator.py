
"""Agno Team coordinator with persistent user memory."""

import time
import uuid

from agno.team import Team
from agno.team.mode import TeamMode
from agno.db.sqlite import SqliteDb

from app.agents import calculator, general, retriever
from app.config import Settings
from app.llm import LLMError, build_model, run_team
from app.rag.store import KnowledgeBase
from app.schemas import RouteDecision, Trace
from app.tracing import write_trace


class Coordinator:
    """Application-level manager for the Agno multi-agent system."""

    def __init__(
        self,
        settings: Settings | None = None,
        user_id: str = "local-user",
        session_id: str | None = None,
    ):
        self.settings = settings or Settings()
        self.user_id = user_id
        self.session_id = session_id or str(uuid.uuid4())

        self.memory_db = SqliteDb(
            db_file=self.settings.memory_db_path,
        )

        self.kb = KnowledgeBase(self.settings)

        try:
            self.kb.ingest()
        except Exception:
            self.kb.close()
            if self.memory_db.db_engine:
                self.memory_db.db_engine.dispose()
            raise

    def close(self) -> None:
        """Close application database connections."""

        self.kb.close()

        if self.memory_db.db_engine:
            self.memory_db.db_engine.dispose()

    def _build_team(self, trace: Trace) -> Team:
        """Create the Agno Team with specialist agents and persistent memory."""

        return Team(
            name="AI Research Assistant",
            mode=TeamMode.coordinate,
            model=build_model(self.settings),
            db=self.memory_db,
            enable_agentic_memory=False,
            update_memory_on_run=True,
            add_memories_to_context=True,
            members=[
                retriever.build_retriever_agent(
                    self.settings, self.kb, trace
                ),
                general.build_general_agent(
                    self.settings, trace
                ),
                calculator.build_calculator_agent(
                    self.settings, trace
                ),
            ],
            instructions=[
                "You are the coordinator of an AI Research Assistant.",
                "Delegate internal document questions to the Retriever Agent.",
                "Delegate arithmetic and calculation questions to the Calculator Agent.",
                "The Calculator Agent must handle all arithmetic calculations.",
                "Never calculate mentally or let the General Agent perform arithmetic.",
                "Delegate general reasoning and external information questions "
                "to the General Agent.",
                "For questions requiring internal evidence and calculations, "
                "use both the Retriever Agent and Calculator Agent.",
                "For questions requiring internal evidence and general reasoning, "
                "use the relevant specialist agents.",
                "Use retrieved document evidence for internal company facts.",
                "Never invent internal facts or citations.",
                "Preserve citations from the Retriever Agent.",
                "Clearly identify mocked web-search results as mocked.",
                "Combine specialist findings into one accurate answer.",
            ],
            max_iterations=4,
            store_member_responses=True,
            show_members_responses=True,
            telemetry=False,
        )

    def _record_route(self, trace: Trace) -> None:
        """Determine participation from actual agent and tool activity."""

        participated = set(trace.agents_used)
        called_tools = {call.tool for call in trace.tool_calls}

        used_retriever = (
            retriever.NAME in participated
            or bool(
                called_tools
                & {"search_knowledge_base", "lookup_section"}
            )
        )

        used_general = (
            general.NAME in participated
            or "search_web" in called_tools
        )

        used_calculator = (
            calculator.NAME in participated
            or "calculator" in called_tools
        )

        agents = []

        if used_retriever:
            agents.append("retriever")

        if used_general:
            agents.append("general")

        if used_calculator:
            agents.append("calculator")

        if not agents:
            trace.route = None
            trace.notes.append(
                "Agno did not provide verifiable specialist participation."
            )
            return

        if len(agents) > 1:
            intent = "hybrid"
        elif used_retriever:
            intent = "knowledge"
        elif used_calculator:
            intent = "calculation"
        elif "search_web" in called_tools:
            intent = "web"
        else:
            intent = "general"

        trace.route = RouteDecision(
            intent=intent,
            agents=agents,
            method="llm",
            reason="Agno Team coordinated the specialist agents.",
        )

    def ask(self, query: str) -> Trace:
        """Execute a query through the Agno Team and capture its trace."""

        trace = Trace(query=query)
        start = time.perf_counter()

        try:
            team = self._build_team(trace)

            output = run_team(
                team,
                query,
                trace,
                user_id=self.user_id,
                session_id=self.session_id,
            )

            trace.answer = str(output.content).strip()

            for response in output.member_responses or []:
                name = getattr(response, "agent_name", None)

                if name and name not in trace.agents_used:
                    trace.agents_used.append(name)

            self._record_route(trace)

        except LLMError as error:
            trace.answer = f"The model request failed. {error}"
            trace.notes.append(
                "The request could not be completed by the Agno Team."
            )

        except Exception as error:
            trace.answer = (
                "The AI Research Assistant encountered an unexpected error: "
                f"{type(error).__name__}: {error}"
            )
            trace.notes.append(
                f"Coordinator error: {type(error).__name__}: {error}"
            )

        if any(call.tool == "search_web" for call in trace.tool_calls):
            trace.answer += (
                "\n\n[Web search is MOCKED: placeholder data, not live results.]"
            )

        trace.seconds = round(time.perf_counter() - start, 2)
        write_trace(trace, self.settings.trace_file)

        return trace
