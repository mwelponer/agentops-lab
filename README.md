
# AgentOps Lab

A production-oriented RAG and AI agent platform focused on
reliability, observability and evaluation.

## Objectives

- Asynchronous AI application architecture
- Retrieval-Augmented Generation (RAG)
- Tool-using AI agents
- Distributed background execution
- Automated agent evaluation
- Observability and cost tracking

## Technology Stack

- Python 3.12+
- FastAPI
- PostgreSQL + pgvector
- Redis
- Celery
- LangGraph
- LiteLLM
- OpenTelemetry
- Docker Compose

## Development Setup

### Requirements

- Python 3.12+
- uv
- Docker Desktop

### Installation

```bash
git clone <your-private-repository-url>
cd agentops-lab

uv sync
cp .env.example .env

docker compose up -d

docker compose exec postgres psql \
  -U agentops -d agentops \
  -c "CREATE EXTENSION IF NOT EXISTS vector;"

uv run uvicorn app.main:app --reload
```

### API Documentation

http://localhost:8000/docs

## Project Status

Completed milestones:

- **M1 — Foundation.** FastAPI app, Docker Compose (PostgreSQL 16 + pgvector, Redis 7), configuration, health checks, pytest, and Ruff.
- **M2.1 — Database models and migrations.** `Document` and `DocumentChunk`, 384-dimensional embeddings, HNSW index, Alembic.
- **M2.2 — Embedding service.** Local Sentence Transformers model, lazy load, batch embeddings, normalized vectors.
- **M2.3 — Chunking and ingestion.** Overlapping chunks, SHA-256 deduplication, ingestion service with caller-managed transactions.
- **M2.4 — Document ingestion API.** `POST /documents`, including duplicate detection.
- **M2.5 — Semantic retrieval.** pgvector cosine search over stored chunks.
- **M2.6 — RAG search API.** `POST /rag/search` returns the nearest chunks with source document and similarity.
- **M3.1 — LLM abstraction.** LiteLLM integration, provider-independent LLMProvider interface, typed chat messages and responses, token usage tracking, and mock-based unit tests.
- **M3.2 — Workflow state.** Typed LangGraph-compatible RAG workflow state using TypedDict.
- **M3.3 — Retrieval node.** LangGraph-compatible retrieval node reusing the existing RetrievalService with dependency injection.
- **M3.4 — Context assembly and generation.** Bounded, source-labelled context assembly, LLM generation node, prompt-injection-aware system instructions, and token usage capture.

In progress:

M3 — Multi-step RAG workflow.
M3.5 — Answer and citation validation.
M3.6 — LangGraph orchestration and POST /rag/ask API.
M3.7 — Integration tests and end-to-end verification.

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.