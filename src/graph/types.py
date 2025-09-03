from langgraph.prebuilt.chat_agent_executor import AgentState

from src.rag import Resource


class State(AgentState):
    """State for the agent system, extends AgentState with next field."""

    # Runtime Variables
    user_id: str = ""
    resources: list[Resource] = []
    context: str = ""
