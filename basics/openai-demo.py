from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI

load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
llm = ChatOpenAI(
    model="gpt-5-nano",
    # stream_usage=True,
    # temperature=None,
    # max_tokens=None,
    # timeout=None,
    # reasoning_effort="low",
    # max_retries=2,
    api_key=OPENAI_API_KEY
    # base_url="...",
    # organization="...",
    # other params...
)

question=input("Enter the question -> ")
response = llm.invoke(question)
print(response.content)