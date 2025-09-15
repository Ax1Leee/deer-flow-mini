import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()

gpt_oss = ChatOllama(
    model="gpt-oss:latest",
    temperature=0,
    # other params...
)

doubao_1_5_pro = ChatOpenAI(
    model="doubao-1-5-pro-32k-250115",
    base_url="https://ark.cn-beijing.volces.com/api/v3/",
    api_key=os.getenv("DOUBAO_API_KEY"),
    temperature=0,
)

chat_model = gpt_oss


if __name__ == "__main__":
    print(chat_model.invoke("你好, GPT").content)
