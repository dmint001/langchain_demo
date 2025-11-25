from dotenv import load_dotenv
import os
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

outline_prompt = PromptTemplate(
    input_variables=["topic"],
    template="""You are a professional blogger.
                Create an outline for a blog post on the following topic: {topic}
                The outline should include:
                    - Introduction
                    - 3 main points with subpoints
                    - Conclusion""",
)

summary_prompt = PromptTemplate(
    input_variables=["outline"],
    template="""You are a professional blogger.
                Write an engaging introduction paragraph based on the following
                outline:{outline}
                The introduction should hook the reader and provide a brief
                overview of the topic.""",
)


llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY
)

outline_chain = outline_prompt | llm | StrOutputParser() | (lambda outline: (st.write("Generated Outline:"), st.write(outline), outline)[2])
summary_chain = summary_prompt | llm 
final_chain = outline_chain | summary_chain

st.title("Blog Post Generator")

topic = st.text_input("Enter the topic for the blog -> ")
 

if topic:

    response = final_chain.invoke({"topic": topic} )

    # Show model response
    st.write(response.content)

    # Show token usage inside Streamlit
    usage = response.response_metadata.get("token_usage", {})
    st.write(f"**Total Tokens:** {usage.get('total_tokens', 0)}")