from dotenv import load_dotenv
import os
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.callbacks import StdOutCallbackHandler
from langchain_core.prompts import PromptTemplate



load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

prompt_template = PromptTemplate(
    input_variables=["country","no_of_paras","language"],
    template="""You are an expert in traditional cuisines.
You provide information about a specific dish from a specific country.
Avoid giving information about fictional places. 
If the country is fictional or non-existent answer: I don't know.
Answer the question: What is the traditional cuisine of {country}?
Provide the answer in {no_of_paras} paragraphs in {language} language.""",
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY
)

st.title("Cuisine Finder")

country = st.text_input("Enter the Country ")
number_of_paras = st.number_input("Number of Paragraphs", min_value=1, max_value=10, value=2)
language = st.selectbox("Select Language", options=["English", "Spanish", "French", "German", "Italian","Hindi","Bengali"], index=0)

if country:
    # Callback prints token usage + trace to your terminal
    callback = StdOutCallbackHandler()

    response = llm.invoke(
        prompt_template.format(country=country, no_of_paras=number_of_paras, language=language),
        config={"callbacks": [callback]}
    )

    # Show model response
    st.write(response.content)

    # Show token usage inside Streamlit
    usage = response.response_metadata.get("token_usage", {})
    st.write(f"**Total Tokens:** {usage.get('total_tokens', 0)}")