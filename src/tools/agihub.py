import json
import os
import requests

from dotenv import load_dotenv
from langchain.agents import tool

load_dotenv()


@tool
def web_search(input_query: str) -> str:
    """
    Search the web for the given query.

    Args:
        query: The query to search for
    Return:
        The search results
    """
    url = "https://search.bytedance.net/plugin/openapi/online/single"
    headers = {
        "Content-Type": "application/json",
    }
    data = {
        "plugin_id": "47",
        "tool_name": "SearchPlugin",
        "ak": os.getenv("AGIHUB_API_KEY"),
        "thought": json.dumps({"input_query": input_query})
    }
    res = requests.post(url, headers=headers, json=data)
    return res.json()["plugin_observation"]["natural_language_desc"]


if __name__ == "__main__":
    print(web_search.invoke("欧国联决赛"))
