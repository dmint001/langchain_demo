from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_community.chat_message_histories.in_memory import ChatMessageHistory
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

history_for_chain = ChatMessageHistory()

chain_with_history = RunnableWithMessageHistory(
    chain,
    lambda session_id: history_for_chain,
    input_messages_key="input",
    history_messages_key="chat_history"
)

print("Agile Guide")

while True: 
    question = input("Enter your query -> ")  
    if question:
        response = chain_with_history.invoke(
            {"input": question},
            {"configurable": {"session_id": "default"}}
)

    # Show model response
    print(response.content)

    # Show token usage inside Streamlit
    usage = response.response_metadata.get("token_usage", {})
    print(f"**Total Tokens:** {usage.get('total_tokens', 0)}")