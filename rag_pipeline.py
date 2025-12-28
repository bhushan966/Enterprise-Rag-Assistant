import config
import os
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate


VECTORSTORE_PATH = "vectorstore"

if not os.path.exists(VECTORSTORE_PATH):
    raise RuntimeError("Vector store not found. Run 'python ingest.py' first.")

def get_rag_response(query: str):
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vectorstore = FAISS.load_local(VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True)
    
    docs = vectorstore.similarity_search(query, k=3)

    context = "\n\n".join([doc.page_content for doc in docs])
    
    prompt = PromptTemplate(
        template="""
You are an Enterprise Knowledge Intelligence Assistant.

Rules:
- Use ONLY the provided context
- Do NOT hallucinate
- If the answer is not present in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
""",
        input_variables=["context", "question"]
    )
    
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.2)
    
    response = llm.invoke(prompt.format(context=context, question=query))
    
    return response.content, docs
