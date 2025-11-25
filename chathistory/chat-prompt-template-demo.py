from dotenv import load_dotenv
import os
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate




load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a Agile coach.Answer any question related to agile planning"), 
    ("human","{input}")
])



llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY
)

st.title("Agile Guide")

input = st.text_input("Enter your query -> ")  

chain = prompt_template | llm


if input:


    response = chain.invoke({
       "input": input
    })

    # Show model response
    st.write(response.content)

    # Show token usage inside Streamlit
    usage = response.response_metadata.get("token_usage", {})
    st.write(f"**Total Tokens:** {usage.get('total_tokens', 0)}")