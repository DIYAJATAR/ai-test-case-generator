"""
app.py
Simple Streamlit UI wrapping the RAG test case generation pipeline.

Run with:
    streamlit run app.py
"""

import tempfile

import streamlit as st

from src.document_loader import load_document_text, chunk_text
from src.vector_store import VectorStore
from src.llm_client import generate_test_cases

st.set_page_config(page_title="AI Test Case Generator", page_icon="🧪")

st.title("🧪 AI-Powered Test Case Generator")
st.caption("Upload a requirements document, describe a feature, and get structured test cases — powered by a local RAG pipeline and a free Hugging Face model.")

uploaded_file = st.file_uploader("Upload requirements document (.txt, .md, or .pdf)", type=["txt", "md", "pdf"])
feature_name = st.text_input("Feature to generate test cases for", placeholder="e.g. User Login")

generate_clicked = st.button("Generate Test Cases", type="primary")

if generate_clicked:
    if not uploaded_file or not feature_name:
        st.warning("Please upload a document and enter a feature name.")
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix="_" + uploaded_file.name) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        with st.spinner("Reading and chunking document..."):
            text = load_document_text(tmp_path)
            chunks = chunk_text(text)
            st.info(f"Document split into {len(chunks)} chunks.")

        with st.spinner("Building embedding index locally..."):
            store = VectorStore()
            store.build(chunks)

        with st.spinner(f"Retrieving context relevant to '{feature_name}'..."):
            results = store.search(feature_name)
            context_chunks = [chunk for chunk, _ in results]

        with st.expander("Retrieved context (what the model saw)"):
            for i, chunk in enumerate(context_chunks, start=1):
                st.markdown(f"**Chunk {i}:**")
                st.text(chunk)

        try:
            with st.spinner("Generating test cases..."):
                output = generate_test_cases(feature_name, context_chunks)
            st.subheader("Generated Test Cases")
            st.markdown(output)
        except EnvironmentError as e:
            st.error(str(e))
        except RuntimeError as e:
            st.warning(str(e))
