from langgraph_supervisor import create_supervisor

from src.agents.planner import planner
from src.agents.researcher import researcher
from src.graph.types import State
from src.models import chat_model
from src.prompts.template import apply_prompt_template

supervisor = create_supervisor(
    [planner, researcher],
    model=chat_model,
    prompt=lambda state: apply_prompt_template("supervisor", state),
    state_schema=State,
).compile()
