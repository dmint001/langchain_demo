from dotenv import load_dotenv
import os
from langchain_ollama import OllamaEmbeddings
import numpy as np

load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
llm = OllamaEmbeddings(
    model="mistral:latest",
)

firstQuery=input("Enter the first query -> ")
secondQuery=input("Enter the second query -> ")

resp_firstQuery = llm.embed_query(firstQuery)
resp_secondQuery = llm.embed_query(secondQuery)

similarity = np.dot(resp_firstQuery, resp_secondQuery)
print(similarity*100,'% similar')