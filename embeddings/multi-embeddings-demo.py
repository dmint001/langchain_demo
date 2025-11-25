from dotenv import load_dotenv
import os
from langchain_openai import OpenAIEmbeddings
import numpy as np
load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
llm = OpenAIEmbeddings(
    api_key=OPENAI_API_KEY
)
lines_list = []
def read_text_file(file_path):
    try:
        with open(file_path, 'r') as file:
            for line in file:
                lines_list.append(line.strip())
        return lines_list
    except Exception as e:
        print(f"Error reading file: {e}")
        return []
    except FileNotFoundError:
        print("The specified file was not found.")
        return []
    except IOError:
        print("An error occurred while reading the file.")
        return [] 

read_text_file('embeddings/sample.txt')

embeddings_list = []
response =   llm.embed_documents(lines_list)
print(response[0])
print(len(response)) 

