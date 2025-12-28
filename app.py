import streamlit as st
import os
from ingest import load_documents_from_files, split_documents, update_vectorstore
from rag_pipeline import get_rag_response
import config

st.set_page_config(page_title="Enterprise Knowledge Assistant")
st.title("Enterprise Knowledge Intelligence Assistant")

DATA_PATH = "data"
os.makedirs(DATA_PATH, exist_ok=True)

# PDF Upload Section
st.sidebar.header("Upload Enterprise Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    saved_paths = []
    for file in uploaded_files:
        file_path = os.path.join(DATA_PATH, file.name)
        with open(file_path, "wb") as f:
            f.write(file.read())
        saved_paths.append(file_path)

    docs = load_documents_from_files(saved_paths)
    chunks = split_documents(docs)
    update_vectorstore(chunks)

    st.sidebar.success(" Documents ingested successfully!")

#Query Section
query = st.text_input("Ask a question from enterprise knowledge")

if query:
    with st.spinner("Retrieving knowledge..."):
        answer, sources = get_rag_response(query)

    st.subheader("Answer")
    st.write(answer)

    with st.expander("Source Documents"):
        for i, doc in enumerate(sources, 1):
            st.markdown(f"**Source {i}**")
            st.caption(doc.metadata.get("source", "Unknown"))
            st.write(doc.page_content[:400] + "...")
