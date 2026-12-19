# Secure Agentic RAG

A security-focused Retrieval-Augmented Generation (RAG) system that combines hybrid search, agentic workflows, LLM-powered responses, and input/output guardrails.

Built to explore practical AI engineering concepts, including RAG pipelines, vector databases, agent orchestration, prompt-injection detection, API security, and evaluation.

## Overview

Secure Agentic RAG lets users ask questions about an indexed knowledge base and receive context-aware answers with source citations.

The project currently uses a NIST security-document corpus:

- NIST SP 800-53 Revision 5
- NIST SP 800-171 Revision 3
- NIST AI Risk Management Framework
- FIPS 199
- FIPS 200

### Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Input Guardrails]
    B --> C{Pipeline}
    C -->|Vanilla RAG| D[Hybrid Retrieval]
    C -->|Agentic RAG| E[LangGraph Agent]
    E --> D
    D --> F[Optional Reranking]
    F --> G[Context Assembly]
    G --> H[LLM Response Generation]
    H --> I[Output Guardrails]
    I --> J[Cited Answer]
```

## Key Features

- **Vanilla and Agentic RAG:** Compare a traditional retrieve-and-generate pipeline with an agentic workflow orchestrated through LangGraph.
- **Hybrid Retrieval:** Combines SQLite FTS5 BM25 search and FAISS dense-vector retrieval using Reciprocal Rank Fusion (RRF).
- **Reranking:** Supports optional LLM-based and cross-encoder reranking.
- **Multiple LLM Providers:** Supports Groq, OpenAI, Anthropic, Google, and Ollama through provider adapters.
- **Security Guardrails:** Includes PII detection, prompt-injection screening, refusal handling, and audit logging.
- **Vector Search:** Uses embeddings and FAISS for semantic retrieval.
- **REST API:** FastAPI endpoints for querying, searching, health checks, and statistics.
- **Streamlit UI:** Interactive interface for selecting providers, retrieval modes, pipelines, and reranking options.
- **Evaluation:** Includes an evaluation harness and tests for retrieval, generation, and security behavior.
- **Observability:** Includes OpenTelemetry instrumentation and token/usage tracking.

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python 3.12 |
| LLM orchestration | LangGraph |
| LLM providers | Groq, OpenAI, Anthropic, Google, Ollama |
| RAG | Hybrid retrieval, RRF, reranking |
| Embeddings | Ollama, Sentence Transformers |
| Vector search | FAISS |
| Keyword search | SQLite FTS5 |
| Backend | FastAPI |
| Frontend | Streamlit |
| Validation | Pydantic |
| Security | PII detection, prompt-injection screening, audit logging |
| Observability | OpenTelemetry |
| Tool integration | MCP |

## Project Structure

```text
secure-agentic-rag/
├── config.yaml
├── guardrails.yaml
├── data/
│   ├── corpus/
│   └── index/
├── docs/
├── evals/
├── src/
│   └── agentic_rag/
│       ├── agent/
│       ├── api/
│       ├── evals/
│       ├── guardrails/
│       ├── ingest/
│       ├── observability/
│       ├── pipeline/
│       ├── prompts/
│       ├── providers/
│       ├── rerank/
│       ├── retrieval/
│       ├── cli.py
│       ├── config.py
│       └── tokens.py
├── tests/
├── .env.example
├── pyproject.toml
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) for local embeddings and optional local LLM inference
- Git

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd secure-agentic-rag
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Configure environment variables

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Add the credentials for the provider you want to use. For Groq, for example:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep `.env` private. Never commit API keys or other credentials.

### 4. Configure embeddings

Start Ollama and pull the embedding model:

```bash
ollama pull all-minilm
```

The current configuration uses Ollama with `all-minilm` for embeddings. Check `config.yaml` if you want to change the model or provider.

### 5. Ingest and index documents

```bash
uv run agentic-rag ingest
uv run agentic-rag index
```

This prepares the corpus and builds the retrieval indexes.

### 6. Run a query

```bash
uv run agentic-rag ask "Explain the purpose of access control in NIST SP 800-53." --provider groq
```

Use `--provider ollama` for local LLM inference when configured.

## Running the Application

The project provides a FastAPI backend and Streamlit frontend.

### Start the API

In the first terminal:

```powershell
$env:AGENTIC_RAG_API__TOKEN = "dev-secret-token"
uv run uvicorn agentic_rag.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

### Start the Streamlit UI

In a second terminal:

```powershell
$env:AGENTIC_RAG_API__TOKEN = "dev-secret-token"
uv run streamlit run src/agentic_rag/ui/app.py
```

Open the Streamlit URL displayed in your terminal.

The UI allows you to configure:

- LLM provider
- Vanilla or agentic pipeline
- Hybrid, dense, or BM25 retrieval
- Optional reranking

It also displays source citations, guardrail results, usage, and performance information.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | API health check |
| POST | `/ask` | Generate an answer |
| GET | `/search` | Search the indexed knowledge base |
| GET | `/stats` | Retrieve usage statistics |

Protected endpoints require a Bearer token.

## Security Features

Security is a core part of the project rather than an optional add-on.

Current security capabilities include:

- Input PII detection
- Prompt-injection screening
- Retrieved-content security checks
- Output PII scanning
- Refusal handling
- Audit logging
- API bearer-token authentication
- Rate limiting

Prompt-injection screening is a mitigation, not a guarantee that every attack will be detected.

## Testing and Code Quality

Run the test suite:

```bash
uv run pytest
```

Run lint checks:

```bash
uv run ruff check .
```

Check formatting:

```bash
uv run ruff format --check .
```

## Project Goals

This project is intended to demonstrate practical implementation of:

1. LLM provider integrations
2. Document ingestion and processing
3. Embeddings and semantic search
4. Hybrid retrieval and reranking
5. RAG pipeline design
6. Agentic workflows with LangGraph
7. Security guardrails for LLM applications
8. API development and authentication
9. Evaluation and observability

## Current Scope

- The knowledge base is built from the configured NIST corpus.
- Document ingestion and indexing are separate steps.
- The Streamlit UI queries the existing indexed knowledge base.
- PDF upload through the UI is not currently implemented.
- Results depend on the selected LLM provider, retrieval configuration, and indexed content.

## License

MIT License. See [LICENSE](LICENSE).
