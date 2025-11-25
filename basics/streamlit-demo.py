from dotenv import load_dotenv
import os
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.callbacks import StdOutCallbackHandler

load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY
)

st.title("Ask Anything")

question = st.text_input("Enter the question -> ")

if question:
    # Callback prints token usage + trace to your terminal
    callback = StdOutCallbackHandler()

    response = llm.invoke(
        question,
        config={"callbacks": [callback]}
    )

    # Show model response
    st.write(response.content)

    # Show token usage inside Streamlit
    usage = response.response_metadata.get("token_usage", {})
    st.write(f"**Total Tokens:** {usage.get('total_tokens', 0)}")