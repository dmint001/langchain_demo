from dotenv import load_dotenv
import os
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.callbacks import StdOutCallbackHandler
from langchain_core.prompts import PromptTemplate



load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

prompt_template = PromptTemplate(
    input_variables=["position","company","strengths","weaknesses"],
    template="""You are a career coach. Provide tailored interview tips for the
position of {position} at {company}.
Highlight your strengths in {strengths} and prepare for questions
about your weaknesses such as {weaknesses}.""",
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY
)

st.title("Interview Tips Generator")

position = st.text_input("Enter the position you are applying for -> ")
company = st.text_input("Enter the company name -> ")
strengths = st.text_area("Enter your strengths (comma separated) -> ",height=100)
weaknesses = st.text_area("Enter your weaknesses (comma separated) -> ",height=100) 

if position and company and strengths and weaknesses:
    # Callback prints token usage + trace to your terminal
    callback = StdOutCallbackHandler()

    response = llm.invoke(
        prompt_template.format(
            position=position,
            company=company,
            strengths=strengths,
            weaknesses=weaknesses
        ),
        config={"callbacks": [callback]}
    )

    # Show model response
    st.write(response.content)

    # Show token usage inside Streamlit
    usage = response.response_metadata.get("token_usage", {})
    st.write(f"**Total Tokens:** {usage.get('total_tokens', 0)}")