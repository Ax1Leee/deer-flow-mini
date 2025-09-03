import os

from datetime import datetime
from jinja2 import Environment, FileSystemLoader
from langgraph.prebuilt.chat_agent_executor import AgentState

from src.graph.types import State


def apply_prompt_template(
    prompt_name: str, state: AgentState
) -> list:
    """
    Apply template variables to a prompt template and return formatted messages.

    Args:
        prompt_name: Name of the prompt template to use
        state: Current agent state containing variables to substitute

    Returns:
        List of messages with the system prompt as the first message
    """
    # Convert state to dict for template rendering
    state_vars = {
        "CURRENT_TIME": datetime.now().strftime("%a %b %d %Y %H:%M:%S %z"),
        **state,
    }

    try:
        # Initialize jinja2 environment
        template_dir = os.path.join(os.path.dirname(__file__), "templates")
        loader = FileSystemLoader(template_dir)
        env = Environment(loader=loader)

        template = env.get_template(f"{prompt_name}.jinja-md")
        system_prompt = template.render(**state_vars)
        return [{"role": "system", "content": system_prompt}] + state["messages"]
    except Exception as e:
        raise ValueError(f"Error applying template {prompt_name}: {e}")


if __name__ == "__main__":
    test_state = {
        "messages": [{"role": "user", "content": "test message"}],
    }

    print(apply_prompt_template("supervisor", test_state))
