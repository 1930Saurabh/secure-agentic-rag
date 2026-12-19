"""Streamlit frontend for Secure Agentic RAG."""

from __future__ import annotations

import os

import httpx
import streamlit as st

from agentic_rag.config import get_settings

settings = get_settings()

API_URL = os.getenv("AGENTIC_RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_TOKEN = settings.api.token

st.set_page_config(
    page_title="Secure Agentic RAG",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Secure Agentic RAG")
st.caption("Ask questions. Retrieve knowledge. Inspect security.")

with st.sidebar:
    st.header("Configuration")

    provider = st.selectbox(
        "LLM Provider",
        ["groq", "openai", "anthropic", "google", "ollama"],
        index=0,
    )

    pipeline = st.selectbox(
        "Pipeline",
        ["vanilla", "agentic"],
    )

    retrieval_mode = st.selectbox(
        "Retrieval Mode",
        ["hybrid", "dense", "bm25"],
    )

    rerank = st.selectbox(
        "Reranking",
        ["none", "llm", "cross-encoder"],
    )

    st.divider()

    if st.button("Check API Status"):
        try:
            response = httpx.get(f"{API_URL}/health", timeout=5)
            response.raise_for_status()
            health = response.json()

            st.success("API is online")
            st.json(health)
        except httpx.HTTPError as exc:
            st.error(f"API unavailable: {exc}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("citations"):
            with st.expander("Sources"):
                for citation in message["citations"]:
                    st.write(f"Chunk: {citation['chunk_id']} | Page: {citation['page_start']}")

question = st.chat_input("Ask a question about the indexed NIST knowledge base...")

if question:
    if not API_TOKEN:
        st.error("API token missing. Configure AGENTIC_RAG_API__TOKEN in .env.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"), st.spinner("Searching and generating answer..."):
        try:
            response = httpx.post(
                f"{API_URL}/ask",
                headers={"Authorization": f"Bearer {API_TOKEN}"},
                json={
                    "question": question,
                    "provider": provider,
                    "pipeline": pipeline,
                    "mode": retrieval_mode,
                    "rerank": rerank,
                    "stream": False,
                },
                timeout=180,
            )

            response.raise_for_status()
            result = response.json()

            answer = result["answer"]
            st.markdown(answer)

            if result.get("refusal"):
                st.warning(result.get("refusal_reason") or "Request refused by guardrails.")

            citations = result.get("citations", [])

            if citations:
                with st.expander("Sources"):
                    for citation in citations:
                        st.write(
                            f"**Chunk:** {citation['chunk_id']}  \n"
                            f"**Document:** {citation['doc_id']}  \n"
                            f"**Page:** {citation['page_start']}"
                        )

            with st.expander("Security inspection"):
                st.write("Input guardrails")
                st.json(result["guardrails"]["input"])

                st.write("Output guardrails")
                st.json(result["guardrails"]["output"])

            with st.expander("Usage and performance"):
                st.json(result["usage"])
                st.json(result["timings"])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "citations": citations,
                }
            )

        except httpx.HTTPStatusError as exc:
            st.error(f"API error {exc.response.status_code}: {exc.response.text}")
        except httpx.HTTPError as exc:
            st.error(f"Connection error: {exc}")
