"""Streamlit Chat UI for the Hybrid RAG system."""

from __future__ import annotations

import streamlit as st
from openai import OpenAI

from answer import generate_answer
from config import OPENAI_API_KEY, TOP_K
from hybrid_search import hybrid_search


def _get_client() -> OpenAI:
    return OpenAI(api_key=OPENAI_API_KEY)


def _format_sources(results: list[dict]) -> str:
    """Create a compact source reference block."""
    seen: set[str] = set()
    lines: list[str] = []
    for r in results:
        meta = r.get("metadata", {})
        source = meta.get("file_name", "?")
        pages = f"p.{meta.get('start_page', '?')}"
        if meta.get("start_page") != meta.get("end_page"):
            pages += f"-{meta.get('end_page', '?')}"
        key = f"{source} ({pages})"
        if key not in seen:
            seen.add(key)
            score = r.get("rrf_score", 0)
            lines.append(f"- **{source}** {pages}  (RRF: {score:.4f})")
    return "\n".join(lines)


def main() -> None:
    st.set_page_config(page_title="Hybrid RAG Chat", page_icon=":mag:", layout="wide")
    st.title("Hybrid RAG Chat")
    st.caption("Ask your documents - vector search plus BM25 combined.")

    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Number of results (top-k)", 1, 20, TOP_K)

        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()

        st.markdown("---")
        st.markdown(
            "**How to use:**\n"
            "1. `uv run python pipeline.py` - process PDFs\n"
            "2. `uv run streamlit run app.py` - start the chat\n"
        )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    st.markdown(msg["sources"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching and generating answer..."):
                client = _get_client()

                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]

                results = hybrid_search(prompt, top_k=top_k, client=client)

                answer_text = generate_answer(
                    query=prompt,
                    results=results,
                    chat_history=history,
                    client=client,
                )

            st.markdown(answer_text)

            sources_text = _format_sources(results)
            if sources_text:
                with st.expander("Sources"):
                    st.markdown(sources_text)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer_text, "sources": sources_text}
        )


if __name__ == "__main__":
    main()
