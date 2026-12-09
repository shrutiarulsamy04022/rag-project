import streamlit as st
from sentence_transformers import SentenceTransformer
from rag import DATA_DIR, load_documents, build_index, retrieve, ask_llm


@st.cache_resource
def setup():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    docs = load_documents(DATA_DIR)
    index, chunks, sources = build_index(docs, embedder)
    return embedder, index, chunks, sources


st.title("Document Q&A Assistant (RAG)")
embedder, index, chunks, sources = setup()
st.caption(f"{len(chunks)} chunks indexed from {len(set(sources))} documents")

question = st.chat_input("Ask a question about the documents")
if question:
    hits = retrieve(question, embedder, index, chunks, sources)
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.write(ask_llm(question, hits))
        st.caption("Sources: " + ", ".join(sorted(set(s for _, s in hits))))
        with st.expander("Retrieved chunks"):
            for text, src in hits:
                st.markdown(f"**{src}**")
                st.text(text[:300])