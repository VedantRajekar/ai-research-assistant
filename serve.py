
"""Optional Agno AgentOS server exposing the coordinator as a workflow."""

from agno.os import AgentOS
from agno.workflow import Step, StepInput, StepOutput, Workflow

from app.agents.coordinator import Coordinator


def answer(step_input: StepInput) -> StepOutput:
    workflow_session = step_input.workflow_session

    user_id = (
        workflow_session.user_id
        if workflow_session and workflow_session.user_id
        else "local-user"
    )

    session_id = (
        workflow_session.session_id
        if workflow_session
        else None
    )

    coordinator = Coordinator(
        user_id=user_id,
        session_id=session_id,
    )

    try:
        trace = coordinator.ask(step_input.get_input_as_string() or "")

        context = "\n\n".join(
            (
                f"**{chunk.citation}** "
                f"({'direct lookup' if chunk.score is None else f'relevance {chunk.score}'})"
                f"\n\n{chunk.text}"
            )
            for chunk in trace.chunks
        ) or "_none_"

        handled_by = " -> ".join(trace.agents_used) or "Coordinator"

        content = (
            f"{trace.answer}\n\n"
            f"---\n"
            f"**Handled by:** {handled_by}\n\n"
            f"**Retrieved context:**\n\n{context}"
        )

        return StepOutput(content=content)

    finally:
        coordinator.close()


workflow = Workflow(
    name="Research Assistant",
    steps=[Step(name="coordinate", executor=answer)],
    telemetry=False,
)

agent_os = AgentOS(workflows=[workflow], telemetry=False)
app = agent_os.get_app()


if __name__ == "__main__":
    agent_os.serve(app="serve:app", port=7777)
