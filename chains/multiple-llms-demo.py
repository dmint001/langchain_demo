from dotenv import load_dotenv
import os
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

title_prompt = PromptTemplate(
    input_variables=["topic"],
    template="""You are an experienced speech writer.
                You need to craft an impactful title for a speech on the following topic: {topic}
                Answer exactly with one title.""",
)

speech_prompt = PromptTemplate(
    input_variables=["title"],
    template="""You need to write a powerful speech of 250 words for the following title: {title}""",
)


llm1 = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY
)
llm2 = ChatOllama(model="mistral:latest")

first_chain = title_prompt | llm1 | StrOutputParser() | (lambda title: (st.write (title), title)[1])
second_chain = speech_prompt | llm2 
final_chain = first_chain | second_chain

st.title("Speech Generator")

topic = st.text_input("Enter the topic for the speech -> ")
 

if topic:

    response = final_chain.invoke({"topic": topic} )

    # Show model response
    st.write(response.content)

    # Show token usage inside Streamlit
    usage = response.response_metadata.get("token_usage", {})
    st.write(f"**Total Tokens:** {usage.get('total_tokens', 0)}")