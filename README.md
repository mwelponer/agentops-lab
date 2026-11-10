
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

Milestone 1: Foundation and infrastructure.
