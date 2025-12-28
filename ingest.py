import config
import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

DATA_PATH = "data"
VECTORSTORE_PATH = "vectorstore"

def load_documents():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"'{DATA_PATH}' folder not found. Please create it and add documents.")
    
    documents = []
    for file in os.listdir(DATA_PATH):
        file_path = os.path.join(DATA_PATH, file)
        if file.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
        elif file.endswith(".txt"):
            loader = TextLoader(file_path, encoding="utf-8")
            documents.extend(loader.load())
    
    if not documents:
        raise ValueError("No PDF or TXT documents found in data folder.")
    return documents

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(documents)

def create_vectorstore(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTORSTORE_PATH)
    return vectorstore

def run_ingestion():
    print("Loading documents...")
    docs = load_documents()
    print("Splitting documents...")
    chunks = split_documents(docs)
    print("Creating vector store...")
    create_vectorstore(chunks)
    print("✅ Ingestion completed successfully.")

if __name__ == "__main__":
    run_ingestion()
