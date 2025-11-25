from dotenv import load_dotenv
import os
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser


load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

title_prompt = PromptTemplate(
    input_variables=["topic"],
    template="""You are an experienced speech writer.
                You need to craft an impactful title for a speech on the following topic: {topic}
                Answer exactly with one title.""",
)

speech_prompt = PromptTemplate(
    input_variables=["title","emotion"],
    template="""You need to write a powerful {emotion} speech of 250 words for 
    the following title: {title}
    Format the output with 2 keys "title" and "speech" and fill, the values accordingly."""
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY
)

first_chain = title_prompt | llm | StrOutputParser() | (lambda title: (st.write (title), title)[1])
second_chain = speech_prompt | llm | JsonOutputParser()
final_chain = first_chain |(lambda title:{"title":title, "emotion": emotion})|second_chain

st.title("Speech Generator")

topic = st.text_input("Enter the topic for the speech -> ")
emotion = st.selectbox(
    "Select the emotion for the speech -> ",
    ("Inspiring", "Motivational", "Humorous", "Persuasive", "Informative", "Emotional", "Serious", "Uplifting", "Encouraging", "Thought-Provoking")
)



if topic and emotion:

    response = final_chain.invoke({"topic": topic} )

    # Show model response
    st.write(response)