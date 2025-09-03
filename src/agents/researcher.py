from langgraph.prebuilt import create_react_agent

from src.graph.types import State
from src.models import chat_model
from src.prompts import apply_prompt_template
from src.tools import get_retriever_tool, web_search, web_crawl

researcher = create_react_agent(
    chat_model,
    tools=[get_retriever_tool(), web_search, web_crawl],
    prompt=lambda state: apply_prompt_template("researcher", state),
    name="researcher",
    state_schema=State,
)


if __name__ == "__main__":
    from src.agents.run_agent import run_agent
    
    run_agent(researcher, "介绍一下”苏超“联赛中每一个城市的梗")
