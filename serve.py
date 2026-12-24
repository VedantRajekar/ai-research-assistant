"""Optional Agno AgentOS server. The coordinator is exposed as a workflow."""
from agno.os import AgentOS
from agno.workflow import Step, StepInput, StepOutput, Workflow

from app.agents.coordinator import Coordinator

coordinator = Coordinator()


def answer(step_input: StepInput) -> StepOutput:
    t = coordinator.ask(str(step_input.input))
    context = "\n\n".join(f"**{c.citation}** ({'direct lookup' if c.score is None else f'relevance {c.score}'})\n\n{c.text}" for c in t.chunks) or "_none_"
    return StepOutput(content=f"{t.answer}\n\n---\n**Handled by:** {' → '.join(t.agents_used)}"
                              f"\n\n**Retrieved context:**\n\n{context}")


workflow = Workflow(name="Research Assistant", steps=[Step(name="coordinate", executor=answer)],
                    telemetry=False)
agent_os = AgentOS(workflows=[workflow], telemetry=False)
app = agent_os.get_app()

if __name__ == "__main__":
    agent_os.serve(app="serve:app", port=7777)
