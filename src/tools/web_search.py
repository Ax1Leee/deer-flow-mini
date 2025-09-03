import json

from langchain_tavily import TavilySearch

web_search = TavilySearch(
    name="web_search",
    max_results=5,
)


if __name__ == "__main__":
    print(json.dumps(web_search.invoke("欧国联决赛"), ensure_ascii=False, indent=4))
