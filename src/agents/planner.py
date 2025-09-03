from langgraph.prebuilt import create_react_agent

from src.graph.types import State
from src.models import chat_model
from src.prompts import apply_prompt_template
from src.tools import web_search

planner = create_react_agent(
    chat_model,
    tools=[web_search],
    prompt=lambda state: apply_prompt_template("planner", state),
    name="planner",
    state_schema=State,
)
