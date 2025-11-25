from dotenv import load_dotenv
import os

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser

load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Embeddings + LLM
embeddings = OpenAIEmbeddings(model="text-embedding-3-small",api_key=OPENAI_API_KEY)
llm = ChatOpenAI(model="gpt-4o-mini", api_key=OPENAI_API_KEY)

# Load documents
document = TextLoader("rag/product-data.txt").load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(document)

# Vector DB
vector_store = Chroma.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever()

# Prompt
prompt_template = ChatPromptTemplate.from_messages([
    ("system", 
     """You are an assistant for answering questions.
Use the provided context to answer.
If the answer isn't clear, say 'I don't know'.
Limit to three concise sentences.

Context:
{context}
"""),
    ("human", "{input}")
])

# RAG chain using Runnable
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {
        # make sure retriever gets the input STRING
        "context": (lambda x: x["input"]) | retriever | format_docs,
        #"context": lambda x: format_docs(retriever.invoke(x["input"])),
        "input": lambda x: x["input"]
    }
    | prompt_template
    | llm
    | StrOutputParser()
)

# ---- RUN ----
print("Chat with document")
question = input("Enter your question -> ")

if question:
    response = rag_chain.invoke({"input": question})
    print("\nANSWER:\n", response)