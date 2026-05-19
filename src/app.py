"""Streamlit chat UI for local RAG document Q&A."""
import sys
from pathlib import Path

# Allow `streamlit run src/app.py` from project root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.chain import build_rag_chain
from src.index import clear_index, index_corpus
from src.retriever import build_hybrid_retriever, build_reranked_retriever


@st.cache_resource(show_spinner="Loading RAG pipeline (first run may download models)...")
def load_pipeline():
    parent_retriever, corpus = index_corpus()
    hybrid = build_hybrid_retriever(parent_retriever, corpus)
    retriever = build_reranked_retriever(hybrid)
    chain = build_rag_chain(retriever)
    return chain, retriever


def main():
    st.set_page_config(page_title="Doc Q&A", page_icon="📄", layout="wide")
    st.title("Document Q&A")
    st.caption("Local RAG — hybrid search + reranking + grounded answers")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Settings")
        if st.button("Re-ingest documents", help="Clears Chroma and rebuilds the index"):
            clear_index()
            st.cache_resource.clear()
            st.rerun()
        show_sources = st.checkbox("Show retrieved sources", value=True)
        st.markdown("---")
        st.markdown("**Providers** (via `.env`)")
        st.code("LLM_PROVIDER=ollama\nEMBED_PROVIDER=huggingface", language="bash")

    chain, retriever = load_pipeline()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        history = []
        for m in st.session_state.messages[:-1]:
            if m["role"] == "user":
                history.append(HumanMessage(content=m["content"]))
            else:
                history.append(AIMessage(content=m["content"]))

        with st.chat_message("assistant"):
            with st.spinner("Searching and generating..."):
                try:
                    docs = retriever.invoke(prompt)
                    answer = chain({"input": prompt, "chat_history": history})
                    st.markdown(answer)

                    if show_sources and docs:
                        with st.expander(f"Sources ({len(docs)})"):
                            for i, doc in enumerate(docs, 1):
                                src = doc.metadata.get("source", "n/a")
                                name = Path(src).name
                                st.markdown(f"**{i}. {name}**")
                                preview = doc.page_content[:600]
                                if len(doc.page_content) > 600:
                                    preview += "..."
                                st.caption(preview)
                except Exception as exc:
                    answer = (
                        "Sorry, something went wrong. "
                        "Ensure Ollama is running (`ollama serve`) or set OpenAI keys in `.env`."
                    )
                    st.error(str(exc))
                    st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
