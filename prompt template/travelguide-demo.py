from dotenv import load_dotenv
import os
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.callbacks import StdOutCallbackHandler
from langchain_core.prompts import PromptTemplate



load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

prompt_template = PromptTemplate(
    input_variables=["city","month","language","budget"],
    template="""Welcome to the {city} travel guide!
If you're visiting in {month}, here's what you can do:
1. Must-visit attractions.
2. Local cuisine you must try.
3. Useful phrases in {language}.
4. Tips for traveling on a {budget} budget.
Enjoy your trip!""",
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY
)

st.title("Travel Companion")

city = st.text_input("Enter the city ")
month = st.selectbox("Select Month", options = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"], index=0)
language = st.selectbox("Select Language", options=["English", "Spanish", "French", "German", "Italian","Hindi","Bengali"], index=0)
budget = st.selectbox("Select Budget", options=["low", "medium", "high"], index=1)  

if city and month:
    # Callback prints token usage + trace to your terminal
    callback = StdOutCallbackHandler()

    response = llm.invoke(
        prompt_template.format(city=city, 
                            month=month, 
                            language=language, 
                            budget=budget),
        config={"callbacks": [callback]}
    )

    # Show model response
    st.write(response.content)

    # Show token usage inside Streamlit
    usage = response.response_metadata.get("token_usage", {})
    st.write(f"**Total Tokens:** {usage.get('total_tokens', 0)}")