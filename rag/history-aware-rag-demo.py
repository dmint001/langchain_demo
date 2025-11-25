from dotenv import load_dotenv
import os

import streamlit as st

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser

from langchain_classic.chains import create_history_aware_retriever
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


# --------------------------
# ENV + MODEL SETUP
# --------------------------

load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=OPENAI_API_KEY
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY
)


# --------------------------
# LOAD DOCUMENTS
# --------------------------

document = TextLoader("product-data.txt").load()

# BETTER FAQ SPLITTING → HIGH RETRIEVAL ACCURACY
text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n- **Question:**", "\n####", "\n###", "\n\n"],
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(document)


# --------------------------
# VECTORSTORE + RETRIEVER
# --------------------------

vector_store = Chroma.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever()

multi_retriever = MultiQueryRetriever.from_llm(
    llm=llm,
    retriever=retriever
)


# --------------------------
# FORMAT DOCS
# --------------------------

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# --------------------------
# HISTORY-AWARE QUERY REWRITER
# --------------------------

history_prompt = ChatPromptTemplate.from_messages([
    ("system",
     """Rewrite the user's message into a standalone search query.

Guidelines:
- ALWAYS include specific product names like "XYZ smartphone" or "ABC laptop".
- If the question is vague (ex: "tell me more"), infer topic from chat history.
- Remove conversational fillers: "can you", "tell me", "it", "that", etc.
- Return ONLY the rewritten query."""
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])


history_aware_retriever = create_history_aware_retriever(
    llm,
    multi_retriever,
    history_prompt
)


# --------------------------
# FINAL QA PROMPT (RAG)
# --------------------------

qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     """
You are an assistant that answers using the provided context.

Rules:
- If the context contains ANY product information, you MUST use it.
- If the user asks for features or recommendations related to a product category
  (e.g., “gaming smartphone under $500”), and the context contains ANY smartphone
  (e.g., XYZ smartphone), you are allowed to recommend it **as long as you clearly
  explain why**, based on its listed specs.
- You may generalize logically (e.g., "The XYZ smartphone has 6GB RAM and a 48MP camera,
  which may also make it a decent choice for gaming"), but do NOT invent any unlisted
  features.

If the context truly contains nothing relevant, then state that the information is missing
and give ONLY a generic suggestion.
"""
    ),
    ("system", "Context:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])


# --------------------------
# RAG PIPELINE
# --------------------------

rag_chain = (
    {
        "context": history_aware_retriever | format_docs,
        "input": lambda x: x["input"],
        "chat_history": lambda x: x["chat_history"],
    }
    | qa_prompt
    | llm
    | StrOutputParser()
)


# --------------------------
# HISTORY WRAPPER
# --------------------------

history_for_chain = StreamlitChatMessageHistory()

chain_with_history = RunnableWithMessageHistory(
    rag_chain,
    lambda session_id: history_for_chain,
    input_messages_key="input",
    history_messages_key="chat_history"
)


# --------------------------
# STREAMLIT UI
# --------------------------

st.title("💬 FAQ RAG Chatbot")

question = st.text_input("Ask something:")

if question:
    response = chain_with_history.invoke(
        {"input": question},
        {"configurable": {"session_id": "default"}}
    )
    st.write("### Answer:")
    st.write(response)