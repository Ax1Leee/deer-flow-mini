import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

doubao_1_6_pro = ChatOpenAI(
    model="doubao-1-5-pro-32k-250115",
    base_url="https://ark.cn-beijing.volces.com/api/v3/",
    api_key=os.getenv("DOUBAO_API_KEY"),
    temperature=0,
)

chat_model = doubao_1_6_pro


if __name__ == "__main__":
    print(chat_model.invoke("你好，豆包").content)
