from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma



load_dotenv(override=True)

llm = OllamaEmbeddings(
    model="mistral:latest",
)

document = TextLoader("embeddings/job_listings.txt").load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=10)
chunks = text_splitter.split_documents(document)
db= Chroma.from_documents(chunks, llm)

text=input("Enter the question -> ")

#embedding_vector = llm.embed_query(text)
#docs = db.similarity_search_by_vector(embedding_vector)
retreiver = db.as_retriever()
docs = retreiver.invoke(text)
for doc in docs:
    print(doc.page_content)