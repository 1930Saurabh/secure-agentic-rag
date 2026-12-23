
"""Streamlit dashboard for Secure Agentic RAG."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import streamlit as st

from agentic_rag.config import get_settings

settings = get_settings()

API_URL = os.getenv(
    "AGENTIC_RAG_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")
API_TOKEN = settings.api.token

PROVIDERS = ["groq", "openai", "anthropic", "google", "ollama"]
PIPELINES = ["vanilla", "agentic"]
RETRIEVAL_MODES = ["hybrid", "dense", "bm25"]
RERANKERS = ["none", "llm", "cross-encoder"]

st.set_page_config(
    page_title="Secure Agentic RAG",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# DESIGN SYSTEM
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #f5f7fb;
        color: #172033;
    }

    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e7eaf0;
    }

    [data-testid="stSidebar"] > div {
        padding-top: 1.5rem;
    }

    .block-container {
        max-width: 1500px;
        padding: 2rem 2.5rem 4rem;
    }

    h1, h2, h3 {
        color: #172033;
        letter-spacing: -0.5px;
    }

    h1 {
        font-size: 2rem !important;
        font-weight: 700 !important;
    }

    .muted {
        color: #7b8497;
        font-size: 0.9rem;
    }

    .brand {
        font-size: 1.35rem;
        font-weight: 700;
        color: #172033;
    }

    .brand-subtitle {
        color: #8992a3;
        font-size: 0.78rem;
        margin-top: 3px;
    }

    .hero {
        background: linear-gradient(120deg, #ffffff, #eef3ff);
        border: 1px solid #e4eaf5;
        border-radius: 18px;
        padding: 30px;
        margin: 12px 0 24px;
    }

    .hero-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #172033;
        margin-bottom: 8px;
    }

    .hero-description {
        color: #6f7b90;
        font-size: 0.95rem;
        line-height: 1.7;
        margin: 0;
    }

    .section-label {
        color: #8992a3;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1.1px;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .info-card {
        background: #ffffff;
        border: 1px solid #e7eaf0;
        border-radius: 14px;
        padding: 18px;
        height: 100%;
    }

    .info-card-title {
        font-weight: 700;
        color: #26334b;
        margin-bottom: 7px;
    }

    .info-card-description {
        font-size: 0.83rem;
        color: #8490a3;
        line-height: 1.5;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e7eaf0;
        border-radius: 13px;
        padding: 15px;
    }

    [data-testid="stChatMessage"] {
        background: #ffffff;
        border: 1px solid #e7eaf0;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
    }

    [data-testid="stExpander"] {
        background: #ffffff;
        border: 1px solid #e7eaf0;
        border-radius: 11px;
    }

    div.stButton > button {
        border-radius: 9px;
        min-height: 42px;
        font-weight: 600;
    }

    div[data-testid="stTextInput"] input {
        border-radius: 9px;
    }

    .footer {
        color: #9aa3b2;
        font-size: 0.75rem;
        text-align: center;
        padding-top: 35px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "messages": [],
    "page": "Chat",
    "api_health": None,
    "pending_question": None,
    "search_results": [],
    "search_query": "",
    "stats_data": None,
    "active_document_id": None,
    "active_document_name": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# API HELPERS
# =========================================================

def api_headers() -> dict[str, str]:
    if not API_TOKEN:
        return {}
    return {"Authorization": f"Bearer {API_TOKEN}"}


def api_get(path: str, **params):
    response = httpx.get(
        f"{API_URL}{path}",
        headers=api_headers(),
        params=params,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict):
    response = httpx.post(
        f"{API_URL}{path}",
        headers=api_headers(),
        json=payload,
        timeout=180,
    )
    response.raise_for_status()
    return response.json()


def api_delete(path: str):
    response = httpx.delete(
        f"{API_URL}{path}",
        headers=api_headers(),
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def check_api():
    try:
        health = api_get("/health")
        st.session_state.api_health = health
        return health
    except httpx.HTTPError:
        st.session_state.api_health = None
        return None


def render_error(exc: Exception):
    if isinstance(exc, httpx.HTTPStatusError):
        st.error(
            f"API error {exc.response.status_code}: "
            f"{exc.response.text[:1000]}"
        )
    elif isinstance(exc, httpx.HTTPError):
        st.error(f"Connection error: {exc}")
    else:
        st.error(f"Unexpected error: {exc}")


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">🛡️ Secure RAG</div>
        <div class="brand-subtitle">AI Knowledge & Security Platform</div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown('<div class="section-label">Temporary PDF</div>', unsafe_allow_html=True)
    uploaded_pdf = st.file_uploader(
        "Choose a text-based PDF (max 5 MB, 500 pages)",
        type=["pdf"],
        accept_multiple_files=False,
        key="temporary_pdf_uploader",
    )

    if st.button(
        "Upload PDF for this session",
        disabled=uploaded_pdf is None,
        use_container_width=True,
    ):
        if not API_TOKEN:
            st.error("API token missing. Configure AGENTIC_RAG_API__TOKEN in .env.")
        elif uploaded_pdf is not None and len(uploaded_pdf.getvalue()) > 5 * 1024 * 1024:
            st.error("PDF exceeds the 5 MB upload limit.")
        else:
            try:
                with st.spinner("Extracting and preparing temporary PDF..."):
                    upload_response = httpx.post(
                        f"{API_URL}/upload",
                        content=uploaded_pdf.getvalue(),
                        headers={
                            **api_headers(),
                            "Content-Type": "application/pdf",
                            "X-Filename": uploaded_pdf.name,
                        },
                        timeout=300,
                    )
                    upload_response.raise_for_status()
                    upload_result = upload_response.json()

                previous_document_id = st.session_state.active_document_id
                st.session_state.active_document_id = upload_result["document_id"]
                st.session_state.active_document_name = upload_result["filename"]
                st.session_state.messages = []

                if previous_document_id:
                    try:
                        api_delete(f"/upload/{previous_document_id}")
                    except httpx.HTTPError:
                        st.warning("New PDF is active, but the previous temporary PDF could not be removed.")

                st.success(
                    f"Ready: {upload_result['filename']} · "
                    f"{upload_result['chunks_added']} chunks · "
                    f"{upload_result['pages']} text pages."
                )
                st.caption("Stored in API memory only. It is not added to the permanent knowledge base.")
            except httpx.HTTPStatusError as exc:
                try:
                    detail = exc.response.json().get("detail", exc.response.text)
                except ValueError:
                    detail = exc.response.text
                st.error(f"PDF upload failed: {detail}")
            except httpx.HTTPError as exc:
                st.error(f"Could not reach the API: {exc}")
            except (KeyError, ValueError) as exc:
                st.error(f"Unexpected upload response: {exc}")

    if st.session_state.active_document_id:
        st.success(f"Active PDF: {st.session_state.active_document_name}")
        if st.button("Remove temporary PDF", use_container_width=True):
            try:
                api_delete(f"/upload/{st.session_state.active_document_id}")
                st.session_state.active_document_id = None
                st.session_state.active_document_name = None
                st.session_state.messages = []
                st.success("Temporary PDF removed.")
                st.rerun()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    st.session_state.active_document_id = None
                    st.session_state.active_document_name = None
                    st.session_state.messages = []
                    st.rerun()
                render_error(exc)
            except httpx.HTTPError as exc:
                render_error(exc)
    else:
        st.caption("No temporary PDF active. Chat uses the permanent knowledge base.")

    st.divider()

    st.markdown('<div class="section-label">Workspace</div>', unsafe_allow_html=True)

    page_options = {
        "💬 Chat": "Chat",
        "📚 Knowledge Base": "Knowledge Base",
        "🧪 Evaluations": "Evaluations",
        "⚙️ Technical Analysis": "Technical Analysis",
    }

    selected_page = st.radio(
        "Navigation",
        list(page_options.keys()),
        index=list(page_options.values()).index(st.session_state.page),
        label_visibility="collapsed",
    )

    st.session_state.page = page_options[selected_page]

    st.divider()



    st.markdown('<div class="section-label">Configuration</div>', unsafe_allow_html=True)



    with st.expander("🤖 Model", expanded=True):
        provider = st.selectbox(
            "LLM Provider",
            PROVIDERS,
            index=0,
        )

        pipeline = st.selectbox(
            "Pipeline",
            PIPELINES,
        )

    with st.expander("🔎 Retrieval", expanded=True):
        retrieval_mode = st.selectbox(
            "Retrieval Mode",
            RETRIEVAL_MODES,
        )

        rerank = st.selectbox(
            "Reranking",
            RERANKERS,
        )

    st.divider()

    st.markdown('<div class="section-label">System Status</div>', unsafe_allow_html=True)

    if st.button("↻ Check API Status", use_container_width=True):
        with st.spinner("Checking API..."):
            check_api()

    if st.session_state.api_health:
        st.success("API Connected")
        st.caption(
            f"Version: {st.session_state.api_health.get('version', 'Unknown')}"
        )
        st.caption(
            "Index: "
            + (
                "Loaded"
                if st.session_state.api_health.get("index_loaded")
                else "Not loaded"
            )
        )
    else:
        st.caption("API status not checked.")

    st.divider()

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown(
        '<div class="footer">Secure Agentic RAG · Portfolio Project</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# MAIN HEADER
# =========================================================

header_left, header_right = st.columns([5, 1])

with header_left:
    st.title("🛡️ Secure Agentic RAG")
    st.markdown(
        '<p class="muted">Intelligent retrieval. Agent workflows. Security guardrails.</p>',
        unsafe_allow_html=True,
    )

with header_right:
    st.caption(f"**{provider.title()}**")
    st.caption(f"{pipeline.title()} pipeline")

st.divider()


# =========================================================
# SHARED COMPONENTS
# =========================================================

def render_retrieved_sources(
    sources: list[dict], citations: list[dict] | None = None
):
    """Show every chunk sent to the answer model, not only cited chunks."""
    if not sources:
        st.caption("No retrieved context was returned by the API.")
        return

    cited_ids = {
        item.get("chunk_id")
        for item in (citations or [])
        if item.get("chunk_id")
    }
    st.caption(
        f"{len(sources)} context chunks · "
        f"{len(cited_ids)} cited in the answer"
    )

    for source in sources:
        chunk_id = source.get("chunk_id", "N/A")
        is_cited = chunk_id in cited_ids
        heading = (
            source.get("heading") or source.get("section_id") or "Retrieved chunk"
        )
        page = source.get("page_start")
        page_label = page + 1 if isinstance(page, int) else "N/A"
        score = source.get("score")
        score_label = f"{score:.4f}" if isinstance(score, (int, float)) else "N/A"

        with st.container(border=True):
            title_col, status_col = st.columns([5, 1])
            with title_col:
                st.markdown(f"**{heading}**")
            with status_col:
                st.caption("Cited" if is_cited else "Retrieved")

            st.caption(
                f"Source: {source.get('doc_id', 'Document')} · "
                f"Section: {source.get('section_id') or 'N/A'} · "
                f"Page: {page_label} · Score: {score_label}"
            )
            st.caption(f"Chunk: {chunk_id}")
            st.write(source.get("text", ""))


def render_security(guardrails: dict):
    input_scan = guardrails.get("input") or {}
    output_scan = guardrails.get("output") or {}

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Input Guardrails**")
        st.metric(
            "Blocked",
            "Yes" if input_scan.get("blocked") else "No",
        )
        st.json(input_scan)

    with col2:
        st.markdown("**Output Guardrails**")
        st.metric(
            "Blocked",
            "Yes" if output_scan.get("blocked") else "No",
        )
        st.json(output_scan)

    flagged = guardrails.get("retrieved_flagged_chunk_ids", [])
    st.markdown("**Flagged Retrieved Chunks**")
    st.write(flagged if flagged else "None reported.")


def render_usage(result: dict):
    usage = result.get("usage") or {}
    timings = result.get("timings") or {}

    c1, c2, c3 = st.columns(3)

    c1.metric("Input Tokens", usage.get("input_tokens", 0))
    c2.metric("Output Tokens", usage.get("output_tokens", 0))

    cost = usage.get("cost_usd")
    c3.metric(
        "Estimated Cost",
        f"${cost:.5f}" if isinstance(cost, (int, float)) else "N/A",
    )

    st.markdown("**Stage Timings**")

    if timings:
        st.bar_chart(timings)
    else:
        st.caption("No timing data returned.")


def render_agent_metadata(agent: dict | None):
    if not agent:
        st.caption("No agent metadata returned for this request.")
        return

    st.markdown("**Agent Plan**")
    st.write(agent.get("plan", "N/A"))

    st.markdown("**Sub-queries**")
    sub_queries = agent.get("sub_queries", [])
    if sub_queries:
        for query in sub_queries:
            st.write(f"• {query}")
    else:
        st.write("No sub-queries returned.")

    st.metric("Revisions", agent.get("revisions", 0))

    if agent.get("caveat"):
        st.warning(str(agent["caveat"]))


def execute_question(question: str):
    if not API_TOKEN:
        st.error("API token missing. Configure AGENTIC_RAG_API__TOKEN in .env.")
        return

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    try:
        with st.spinner("Retrieving knowledge and generating answer..."):
            result = api_post(
                "/ask",
                {
                    "question": question,
                    "provider": provider,
                    "pipeline": pipeline,
                    "mode": retrieval_mode,
                    "rerank": rerank,
                    "stream": False,
                    "document_id": st.session_state.active_document_id,
                },
            )

        answer = result["answer"]
        citations = result.get("citations", [])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "citations": citations,
                "result": result,
            }
        )

    except Exception as exc:
        render_error(exc)


def render_chat_history():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant" and message.get("result"):
                result = message["result"]

                if result.get("refusal"):
                    st.warning(
                        result.get("refusal_reason") or "Request refused."
                    )

                with st.expander("📚 Retrieved Sources"):
                    render_retrieved_sources(result.get("retrieved_sources", []), message.get("citations", []))

                with st.expander("🔐 Security Inspection"):
                    render_security(result.get("guardrails") or {})

                with st.expander("📊 Usage & Performance"):
                    render_usage(result)

                with st.expander("🧠 Agent Workflow"):
                    render_agent_metadata(result.get("agent"))


# =========================================================
# PAGE 1 — CHAT
# =========================================================

if st.session_state.page == "Chat":

    chat_scope = (
        f"Ask questions about {st.session_state.active_document_name}."
        if st.session_state.active_document_id
        else "Ask questions about your indexed knowledge base."
    )
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-title">Your Knowledge Assistant</div>
            <p class="hero-description">
                {chat_scope}
                Get grounded answers with citations, inspect retrieval
                results and understand the security checks behind each response.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.messages:

        st.markdown("#### What would you like to explore?")

        if st.session_state.active_document_id:
            suggestions = [
                ("📘 Understand this PDF", "Explain the key concepts in the uploaded PDF."),
                ("🔍 Find key details", "Identify the most important facts in the uploaded PDF."),
                ("🛡️ Security insights", "What security controls or risks are discussed in this PDF?"),
                ("📝 Summarize this PDF", "Summarize the uploaded PDF with its key points."),
            ]
        else:
            suggestions = [
                ("📘 Understand a concept", "Explain the key concepts covered in the indexed documents."),
                ("🔍 Security controls", "Explain the security controls discussed in the documents."),
                ("🛡️ Security recommendations", "What security recommendations are discussed in the corpus?"),
                ("📝 Summarize knowledge", "Summarize the important topics in the indexed knowledge base."),
            ]

        cols = st.columns(2)

        for i, (label, prompt) in enumerate(suggestions):
            with cols[i % 2]:
                if st.button(label, key=f"prompt_{i}", use_container_width=True):
                    st.session_state.pending_question = prompt
                    st.rerun()

    render_chat_history()

    question = st.chat_input("Ask your question...")

    if st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

    if question:
        with st.chat_message("user"):
            st.markdown(question)

        execute_question(question)

        if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
            result = st.session_state.messages[-1]["result"]

            with st.chat_message("assistant"):
                st.markdown(result["answer"])

                if result.get("refusal"):
                    st.warning(
                        result.get("refusal_reason") or "Request refused."
                    )

                with st.expander("📚 Retrieved Sources"):
                    render_retrieved_sources(result.get("retrieved_sources", []), result.get("citations", []))

                with st.expander("🔐 Security Inspection"):
                    render_security(result.get("guardrails") or {})

                with st.expander("📊 Usage & Performance"):
                    render_usage(result)

                with st.expander("🧠 Agent Workflow"):
                    render_agent_metadata(result.get("agent"))


# =========================================================
# PAGE 2 — KNOWLEDGE BASE
# =========================================================

elif st.session_state.page == "Knowledge Base":

    st.title("📚 Knowledge Base")
    st.markdown(
        '<p class="muted">Search and inspect indexed knowledge chunks.</p>',
        unsafe_allow_html=True,
    )

    st.markdown("### Search indexed documents")

    with st.form("knowledge_search"):
        search_query = st.text_input(
            "Search query",
            placeholder="e.g. access control, authentication, risk management...",
        )

        col1, col2 = st.columns(2)

        with col1:
            search_mode = st.selectbox(
                "Retrieval mode",
                RETRIEVAL_MODES,
                index=0,
                key="kb_mode",
            )

        with col2:
            top_k = st.slider(
                "Results",
                min_value=1,
                max_value=20,
                value=5,
            )

        submitted = st.form_submit_button(
            "Search Knowledge Base",
            use_container_width=True,
        )

    if submitted:
        if not API_TOKEN:
            st.error("Configure AGENTIC_RAG_API__TOKEN in .env.")
        elif not search_query.strip():
            st.warning("Enter a search query.")
        else:
            try:
                with st.spinner("Searching indexed chunks..."):
                    search_params = {
                        "q": search_query,
                        "mode": search_mode,
                        "top_k": top_k,
                    }
                    if st.session_state.active_document_id:
                        search_params["document_id"] = st.session_state.active_document_id

                    results = api_get("/search", **search_params)

                st.session_state.search_results = results
                st.session_state.search_query = search_query

            except Exception as exc:
                render_error(exc)

    results = st.session_state.search_results

    if results:
        st.divider()

        st.markdown(
            f"### Search Results "
            f"({len(results)})"
        )
        st.caption(f"Query: {st.session_state.search_query}")
        if st.session_state.active_document_id:
            st.caption(f"Searching temporary PDF: {st.session_state.active_document_name}")
        else:
            st.caption("Searching the permanent indexed corpus.")

        for item in results:
            with st.container(border=True):
                c1, c2 = st.columns([5, 1])

                with c1:
                    st.markdown(
                        f"**{item.get('heading') or 'Retrieved Chunk'}**"
                    )
                    st.caption(
                        f"File: {item.get('filename') or item.get('doc_id')} · "
                        f"Section: {item.get('heading') or item.get('section_id') or 'N/A'} · "
                        f"Page: {item.get('page_number', (item.get('page_start', -1) + 1))}"
                    )

                with c2:
                    st.metric(
                        "Rank",
                        item.get("rank", "-"),
                    )
                    st.caption(
                        f"Score: {item.get('score', 0):.4f}"
                    )

                st.write(item.get("text", ""))

                with st.expander("Chunk Details"):
                    st.write(f"File: {item.get('filename') or 'Permanent corpus document'}")
                    st.write(f"Chunk ID: `{item.get('chunk_id')}`")
                    st.write(f"Document ID: `{item.get('doc_id')}`")
                    st.write(f"Section ID: `{item.get('section_id')}`")
                    st.write(f"Heading: {item.get('heading') or 'N/A'}")
                    st.write(f"Page: {item.get('page_number', (item.get('page_start', -1) + 1))}")

    elif submitted:
        st.info("No results returned.")


# =========================================================
# PAGE 3 — EVALUATIONS
# =========================================================

elif st.session_state.page == "Evaluations":

    st.title("🧪 Evaluation Center")
    st.markdown(
        '<p class="muted">Inspect the evaluation framework and run benchmark workflows.</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <div class="hero-title">Measure retrieval quality</div>
            <p class="hero-description">
                Secure Agentic RAG includes a golden-dataset retrieval
                evaluation and reranking evaluation workflows.
                Run evaluations from the project terminal and inspect
                the generated reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Available evaluation workflows")

    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.markdown("#### 🔎 Retrieval Evaluation")
            st.write(
                "Compare BM25, dense and hybrid retrieval against "
                "the golden evaluation dataset."
            )
            st.code(
                "uv run agentic-rag eval retrieval",
                language="powershell",
            )

    with c2:
        with st.container(border=True):
            st.markdown("#### ↕️ Reranking Evaluation")
            st.write(
                "Evaluate reranking against the retrieval baseline "
                "using the supported rerankers."
            )
            st.code(
                "uv run agentic-rag eval rerank --reranker llm",
                language="powershell",
            )

    st.divider()

    st.markdown("### Evaluation datasets")

    golden_path = Path("evals/golden/v1.jsonl")

    if golden_path.exists():
        st.success("Golden retrieval dataset found.")
        st.caption(str(golden_path))
    else:
        st.warning("Golden dataset not found at evals/golden/v1.jsonl.")

    st.markdown("### Generated reports")

    results_dir = Path("evals/results")

    if results_dir.exists():
        reports = sorted(
            results_dir.glob("*"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )

        if reports:
            for report in reports[:20]:
                st.write(f"📄 `{report.name}`")
        else:
            st.info("No evaluation reports have been generated yet.")
    else:
        st.info(
            "No evaluation results directory exists yet. "
            "Run an evaluation command to generate reports."
        )

    st.caption(
        "Evaluation execution remains in the CLI. "
        "This page does not fabricate benchmark scores."
    )


# =========================================================
# PAGE 4 — TECHNICAL ANALYSIS
# =========================================================

elif st.session_state.page == "Technical Analysis":

    st.title("⚙️ Technical Analysis")
    st.markdown(
        '<p class="muted">Architecture, components and execution flow.</p>',
        unsafe_allow_html=True,
    )

    st.markdown("### System architecture")

    st.graphviz_chart(
        """
        digraph {
            rankdir=TB;
            graph [bgcolor="transparent", nodesep=0.45, ranksep=0.55];
            node [
                shape=box,
                style="rounded,filled",
                fillcolor="#ffffff",
                color="#cbd5e1",
                fontname="Arial",
                fontsize=11,
                margin="0.18,0.12"
            ];
            edge [color="#94a3b8", arrowsize=0.7];

            User -> Streamlit;
            Streamlit -> FastAPI;
            FastAPI -> Auth;
            Auth -> Guardrails;
            Guardrails -> Pipeline;

            Pipeline -> Retrieval;
            Pipeline -> LLM;
            Retrieval -> Qdrant [style=dashed, label="Not used"];
            Retrieval -> HybridIndex;
            Pipeline -> Agent [label="Agentic mode"];
            Pipeline -> Reranker;
            Pipeline -> Metrics;
        }
        """
    )

    st.caption(
        "The active retrieval implementation uses BM25 and dense indexes "
        "with hybrid retrieval. The project does not use Qdrant in this architecture."
    )

    st.divider()

    st.markdown("### Technology stack")

    technologies = [
    ("Frontend", "Streamlit"),
    ("API", "FastAPI"),
    ("Authentication", "Bearer token"),
    ("Orchestration", "LangGraph agentic pipeline"),
    ("Retrieval", "BM25, dense and hybrid retrieval"),
    ("Reranking", "No-op, LLM and cross-encoder"),
    ("LLM providers", "Groq, OpenAI, Anthropic, Google and Ollama"),
    ("Validation", "Pydantic"),
    ("Metrics", "SQLite request ledger"),
    ]

    # Technology stack
    st.markdown("#### Core technologies")

    tech_cols = st.columns(3)

    for index, (category, technology) in enumerate(technologies):
        with tech_cols[index % 3]:
            with st.container(border=True):
                st.caption(category)
                st.markdown(f"**{technology}**")

    st.divider()

    # =====================================================
    # USAGE AND PERFORMANCE ANALYTICS
    # =====================================================

    st.markdown("### Usage & Performance Analytics")
    st.caption(
        "Live statistics collected from the application's SQLite metrics ledger."
    )

    try:
        stats_data = api_get(
            "/stats",
            by="pipeline",
            stages=True,
        )

        pipeline_rows = stats_data.get("summary") or []
        stage_rows = stats_data.get("stages") or []

        if not pipeline_rows:
            st.info(
                "No metrics have been recorded yet. "
                "Run a few queries to populate the analytics dashboard."
            )

        else:
            # Aggregate totals across pipeline groups
            total_requests = sum(
                row.get("requests", 0) for row in pipeline_rows
            )
            total_errors = sum(
                row.get("errors", 0) for row in pipeline_rows
            )
            total_refusals = sum(
                row.get("refusals", 0) for row in pipeline_rows
            )
            total_input_tokens = sum(
                row.get("input_tokens", 0) for row in pipeline_rows
            )
            total_output_tokens = sum(
                row.get("output_tokens", 0) for row in pipeline_rows
            )

            total_tokens = total_input_tokens + total_output_tokens

            available_costs = [
                row["cost_usd"]
                for row in pipeline_rows
                if row.get("cost_usd") is not None
            ]

            total_cost = (
                sum(available_costs)
                if available_costs
                else None
            )

            successful_requests = total_requests - total_errors

            # -------------------------------------------------
            # Request overview
            # -------------------------------------------------

            st.markdown("#### Request overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Requests",
                f"{total_requests:,}",
            )

            col2.metric(
                "Successful Requests",
                f"{successful_requests:,}",
            )

            col3.metric(
                "Errors",
                f"{total_errors:,}",
            )

            col4.metric(
                "Refusals",
                f"{total_refusals:,}",
            )

            # -------------------------------------------------
            # Token usage
            # -------------------------------------------------

            st.markdown("#### Token consumption")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Input Tokens",
                f"{total_input_tokens:,}",
            )

            col2.metric(
                "Output Tokens",
                f"{total_output_tokens:,}",
            )

            col3.metric(
                "Total Tokens",
                f"{total_tokens:,}",
            )

            token_chart_data = {
                "Token Type": ["Input", "Output"],
                "Tokens": [
                    total_input_tokens,
                    total_output_tokens,
                ],
            }

            st.bar_chart(
                token_chart_data,
                x="Token Type",
                y="Tokens",
                use_container_width=True,
            )

            # -------------------------------------------------
            # Cost
            # -------------------------------------------------

            st.markdown("#### Estimated API cost")

            if total_cost is not None:
                st.metric(
                    "Total Recorded Cost",
                    f"${total_cost:.6f}",
                )
            else:
                st.info(
                    "Cost information is unavailable for the recorded requests."
                )

            st.divider()

            # -------------------------------------------------
            # Pipeline analytics
            # -------------------------------------------------

            st.markdown("#### Pipeline analytics")

            pipeline_table = []

            for row in pipeline_rows:
                pipeline_table.append(
                    {
                        "Pipeline": row.get("group", "Unknown"),
                        "Requests": row.get("requests", 0),
                        "Errors": row.get("errors", 0),
                        "Refusals": row.get("refusals", 0),
                        "Input Tokens": row.get("input_tokens", 0),
                        "Output Tokens": row.get("output_tokens", 0),
                        "P50 Latency (s)": round(
                            row.get("latency_p50", 0), 3
                        ),
                        "P95 Latency (s)": round(
                            row.get("latency_p95", 0), 3
                        ),
                    }
                )

            st.dataframe(
                pipeline_table,
                use_container_width=True,
                hide_index=True,
            )

            # -------------------------------------------------
            # Stage performance
            # -------------------------------------------------

            st.markdown("#### Pipeline stage performance")

            if stage_rows:
                stage_table = [
                    {
                        "Stage": row.get("stage", "Unknown"),
                        "Samples": row.get("count", 0),
                        "P50 Latency (s)": round(
                            row.get("p50", 0), 3
                        ),
                        "P95 Latency (s)": round(
                            row.get("p95", 0), 3
                        ),
                    }
                    for row in stage_rows
                ]

                st.dataframe(
                    stage_table,
                    use_container_width=True,
                    hide_index=True,
                )

                st.bar_chart(
                    {
                        row["Stage"]: row["P50 Latency (s)"]
                        for row in stage_table
                    }
                )

            else:
                st.info("No pipeline stage timing data available.")

    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            st.info(
                "Metrics are currently unavailable. "
                "The metrics store may be disabled or no requests "
                "have been recorded yet."
            )
        else:
            render_error(exc)

    except httpx.HTTPError as exc:
        st.error(
            f"Could not connect to the metrics API: {exc}"
        )

    except Exception as exc:
        st.error(
            f"Unable to render analytics dashboard: {exc}"
        )

    st.divider()

    # =====================================================
    # OBSERVABILITY INFORMATION
    # =====================================================

    st.markdown("### Observability")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Request monitoring**")
        st.write("- Request-level metrics")
        st.write("- Token consumption tracking")
        st.write("- API latency measurement")
        st.write("- Error and refusal tracking")

    with col2:
        st.markdown("**Tracing and storage**")
        st.write("- OpenTelemetry instrumentation")
        st.write("- SQLite metrics ledger")
        st.write("- Pipeline stage timing")
        st.write("- Provider-level usage tracking")

    st.caption(
        "Metrics reflect recorded application requests. "
        "They are not estimates of unrecorded activity."
    )