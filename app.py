import streamlit as st
from rag_pipeline import get_rag_response
import config  # ensure API key loaded

st.set_page_config(page_title="Enterprise Knowledge Assistant")
st.title("🏢 Enterprise Knowledge Intelligence Assistant")

query = st.text_input("Ask a question from your enterprise documents")

if query:
    with st.spinner("Searching knowledge base..."):
        answer, source_docs = get_rag_response(query)
    
    st.subheader("Answer")
    st.write(answer)
    
    with st.expander("Sources / Citations"):
        for i, doc in enumerate(source_docs, 1):
            st.markdown(f"**Source {i}:**")
            st.caption(doc.metadata.get("source", "Unknown"))
            st.write(doc.page_content[:400] + "...")
