from dotenv import load_dotenv
import os
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser


load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

subjectline_prompt = PromptTemplate(
    input_variables=["product_name","features"],
    template="""You are an experienced marketing specialist.
                Create a catchy subject line for a marketing
                email promoting the following product: {product_name}.
                Highlight these features: {features}.
                Respond with only the subject line.""",
)

mail_prompt = PromptTemplate(
    input_variables=["product_name","subject_line","target_audience"],
    template="""Write a marketing email of 300 words for the
                product: {product_name}. Use the subject line:
                {subject_line}. Tailor the message for the
                following target audience: {target_audience}.
                Format the output as a JSON object with three
                keys: 'subject', 'audience', 'email' and fill
                them with respective values."""
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY
)

subjectline_chain = subjectline_prompt | llm | StrOutputParser() | (lambda subject_line: (st.write (subject_line), subject_line)[1])
mail_chain = mail_prompt | llm | JsonOutputParser()
final_chain = subjectline_chain |(lambda subject_line :
{"subject_line":subject_line,
"product_name":product_name,
"target_audience":target_audience
})|mail_chain

st.title("Marketing Email Generator")

product_name = st.text_input("Enter product name for marketing -> ")
features = st.text_input("Enter the features of the product -> ")
target_audience = st.text_input("Enter the target audience -> ")



if product_name and features and target_audience:

    response = final_chain.invoke({"product_name": product_name,
    "features":features} )

    # Show model response
    st.write(response)