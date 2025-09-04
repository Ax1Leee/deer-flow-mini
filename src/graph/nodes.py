from langgraph.types import interrupt

from src.graph.types import State


def human_node(state: State):
    feedback = interrupt("Please Review the Plan.")
    return {
        "messages": [
            {
                "role": "user",
                "content": feedback
            }
        ]
    }
