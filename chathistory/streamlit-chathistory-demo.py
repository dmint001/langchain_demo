from dotenv import load_dotenv
import os
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory




load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a Agile coach.Answer any question related to agile planning"), 
    MessagesPlaceholder(variable_name="chat_history"),
    ("human","{input}")
])


llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY
)

chain = prompt_template | llm

history_for_chain = StreamlitChatMessageHistory()

chain_with_history = RunnableWithMessageHistory(
    chain,
    lambda session_id: history_for_chain,
    input_messages_key="input",
    history_messages_key="chat_history"
)

st.title("Agile Guide")

input = st.text_input("Enter your query -> ")  




if input:


    response = chain_with_history.invoke(
        {"input": input},
        {"configurable": {"session_id": "default"}}
)

    # Show model response
    st.write(response.content)

    # Show token usage inside Streamlit
    usage = response.response_metadata.get("token_usage", {})
    st.write(f"**Total Tokens:** {usage.get('total_tokens', 0)}")