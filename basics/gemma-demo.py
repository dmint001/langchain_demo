from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv(override=True)
llm = ChatOllama(model="gemma3:4b")

question=input("Enter the question -> ")
response = llm.invoke(question)
print(response.content)