import os

os.environ["USER_AGENT"] = "Rag url chatbot"

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

from langchain_core.runnables import RunnablePassthrough

from langchain_core.output_parsers import StrOutputParser

#LOAD WEBSITE

url = "https://novoxedtechllp.com"  

loader = WebBaseLoader(url)
documents = loader.load()

print(f"✅ Successfully Loaded {len(documents)} web documents")

#SPLIT TEXT
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

docs = splitter.split_documents(documents)

print(f"✅ Successfully Created {len(docs)} chunks")

#EMBEDDINGS (LOCAL)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


#VECTOR DATABASE ENTRY
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

#LOCAL LLM (OLLAMA)

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)



#PROMPT


prompt = ChatPromptTemplate.from_template("""
Answer the question using ONLY the website context.

Context:
{context}

Question:
{question}

Answer:
""")


#CREATE RAG CHAIN

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

rag_chain=({"context":retriever|format_docs,
            "question":RunnablePassthrough(),
            }|prompt|llm|StrOutputParser())

print("\n✅ Rag url Chatbot Ready!")
print("Type 'exit' to quit.\n")


#CHAT LOOP

while True:
    query = input("Ask a question: ")

    if query.lower() == "exit":
        break

    response = rag_chain.invoke(query)


    print("\n🤖 Answer:")
    print(response)
    print("\n" + "-"*50)