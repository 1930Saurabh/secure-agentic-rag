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

st.subheader("Upload a PDF")
uploaded_pdf = st.file_uploader(
    "Choose a text-based PDF (max 5 MB, 500 pages)",
    type=["pdf"],
    accept_multiple_files=False,
    max_upload_size=5,
)
if st.button("Upload and use PDF temporarily", disabled=uploaded_pdf is None):
    if not API_TOKEN:
        st.error("API token missing. Configure AGENTIC_RAG_API__TOKEN in .env.")
    else:
        if uploaded_pdf.size > 5 * 1024 * 1024:
            st.error("PDF exceeds the 5 MB upload limit.")
            st.stop()
        with st.spinner("Extracting, chunking and preparing temporary retrieval..."):
            try:
                upload_response = httpx.post(
                    f"{API_URL}/upload",
                    content=uploaded_pdf.getvalue(),
                    headers={
                        "Authorization": f"Bearer {API_TOKEN}",
                        "Content-Type": "application/pdf",
                        "X-Filename": uploaded_pdf.name,
                    },
                    timeout=300,
                )
                upload_response.raise_for_status()
                upload_result = upload_response.json()
                previous_document_id = st.session_state.get("active_document_id")
                if previous_document_id:
                    try:
                        httpx.delete(
                            f"{API_URL}/upload/{previous_document_id}",
                            headers={"Authorization": f"Bearer {API_TOKEN}"},
                            timeout=10,
                        )
                    except httpx.HTTPError:
                        pass
                st.session_state.active_document_id = upload_result["document_id"]
                st.session_state.active_document_name = upload_result["filename"]
                st.session_state.messages = []
                st.success(
                    f"Ready: {upload_result['filename']} · "
                    f"{upload_result['chunks_added']} chunks · {upload_result['pages']} text pages."
                )
                st.caption("PDF text and embeddings are held in API memory only. Nothing is added to the permanent knowledge index.")
            except httpx.HTTPStatusError as exc:
                try:
                    detail = exc.response.json().get("detail", exc.response.text)
                except ValueError:
                    detail = exc.response.text
                st.error(f"PDF upload failed: {detail}")
            except httpx.HTTPError as exc:
                st.error(f"Could not reach the API: {exc}")

if st.session_state.get("active_document_id"):
    st.info(f"Active temporary PDF: {st.session_state.get('active_document_name', 'Uploaded document')}")
    if st.button("Remove active PDF"):
        try:
            removal = httpx.delete(
                f"{API_URL}/upload/{st.session_state.active_document_id}",
                headers={"Authorization": f"Bearer {API_TOKEN}"},
                timeout=10,
            )
            removal.raise_for_status()
            st.session_state.pop("active_document_id", None)
            st.session_state.pop("active_document_name", None)
            st.session_state.messages = []
            st.success("Temporary PDF removed from API memory.")
            st.rerun()
        except httpx.HTTPError as exc:
            st.error(f"Could not remove temporary PDF: {exc}")

st.divider()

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

if not st.session_state.messages:
    st.subheader("What would you like to explore?")
    suggestions = [
        ("📘 Understand a concept", "Explain the key concepts covered in the active document."),
        ("🔍 Security controls", "Explain the security controls discussed in the active document."),
        ("🛡️ Security recommendations", "What security recommendations are discussed in the active document?"),
        ("📝 Summarize knowledge", "Summarize the active document."),
    ]
    suggestion_cols = st.columns(2)
    for index, (label, prompt) in enumerate(suggestions):
        with suggestion_cols[index % 2]:
            if st.button(label, key=f"explore_{index}", use_container_width=True):
                st.session_state.pending_question = prompt
                st.rerun()

question = st.chat_input("Ask your question...")
if st.session_state.get("pending_question"):
    question = st.session_state.pop("pending_question")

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
                    "document_id": st.session_state.get("active_document_id"),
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
