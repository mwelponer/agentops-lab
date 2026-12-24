from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.api.dependencies import get_db_session
from app.core.config import settings
from app.db.models import Document, DocumentChunk
from app.main import app
from app.rag.retrieval.service import RetrievalService


class FakeEmbeddingService:
    """Return a deterministic query vector."""

    def embed_text(self, text: str) -> list[float]:
        vector = [0.0] * 384
        vector[0] = 1.0
        return vector


def make_vector(x: float, y: float = 0.0) -> list[float]:
    """Create a 384-dimensional vector."""
    return [x, y] + [0.0] * 382


@asynccontextmanager
async def rag_search_api_client():
    """Run the API against one rolled-back database transaction."""
    engine = create_async_engine(settings.database_url)

    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()

            session_factory = async_sessionmaker(
                bind=connection,
                class_=AsyncSession,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint",
            )

            async def override_get_db_session():
                async with session_factory() as session:
                    yield session

            app.dependency_overrides[get_db_session] = override_get_db_session

            try:
                async with app.router.lifespan_context(app):
                    app.state.retrieval_service = RetrievalService(
                        FakeEmbeddingService()
                    )

                    async with AsyncClient(
                        transport=ASGITransport(app=app),
                        base_url="http://test",
                    ) as client:
                        yield client, session_factory
            finally:
                app.dependency_overrides.pop(get_db_session, None)
                await transaction.rollback()
    finally:
        await engine.dispose()


async def clear_documents(session_factory) -> None:
    """Hide existing rows for this test without committing."""
    async with session_factory() as session, session.begin():
        await session.execute(delete(DocumentChunk))
        await session.execute(delete(Document))


@pytest.mark.asyncio
async def test_rag_search_api_rejects_invalid_requests():
    async with rag_search_api_client() as (client, _session_factory):
        whitespace_response = await client.post(
            "/rag/search",
            json={"query": "   "},
        )
        assert whitespace_response.status_code == 422

        empty_response = await client.post(
            "/rag/search",
            json={"query": ""},
        )
        assert empty_response.status_code == 422

        missing_query_response = await client.post(
            "/rag/search",
            json={"top_k": 3},
        )
        assert missing_query_response.status_code == 422

        invalid_top_k_response = await client.post(
            "/rag/search",
            json={"query": "database settings", "top_k": 0},
        )
        assert invalid_top_k_response.status_code == 422


@pytest.mark.asyncio
async def test_rag_search_api_returns_empty_results_when_knowledge_base_is_empty():
    async with rag_search_api_client() as (client, session_factory):
        await clear_documents(session_factory)

        response = await client.post(
            "/rag/search",
            json={"query": "How is the database configured?"},
        )

        assert response.status_code == 200

        data = response.json()

        assert data["query"] == "How is the database configured?"
        assert data["top_k"] == 5
        assert data["results"] == []


@pytest.mark.asyncio
async def test_rag_search_api_ranks_chunks_by_similarity():
    async with rag_search_api_client() as (client, session_factory):
        await clear_documents(session_factory)

        async with session_factory() as session, session.begin():
            exact_document = Document(
                filename="exact-match.txt",
                content_hash=uuid4().hex,
                status="completed",
            )
            close_document = Document(
                filename="close-match.txt",
                content_hash=uuid4().hex,
                status="completed",
            )
            unrelated_document = Document(
                filename="unrelated.txt",
                content_hash=uuid4().hex,
                status="completed",
            )
            null_embedding_document = Document(
                filename="no-embedding.txt",
                content_hash=uuid4().hex,
                status="completed",
            )

            session.add_all(
                [
                    exact_document,
                    close_document,
                    unrelated_document,
                    null_embedding_document,
                ]
            )
            await session.flush()

            session.add_all(
                [
                    DocumentChunk(
                        document_id=exact_document.id,
                        chunk_index=0,
                        content="Exact semantic match",
                        embedding=make_vector(1.0),
                    ),
                    DocumentChunk(
                        document_id=close_document.id,
                        chunk_index=0,
                        content="Close semantic match",
                        embedding=make_vector(0.8, 0.6),
                    ),
                    DocumentChunk(
                        document_id=unrelated_document.id,
                        chunk_index=0,
                        content="Opposite semantic direction",
                        embedding=make_vector(-1.0),
                    ),
                    DocumentChunk(
                        document_id=null_embedding_document.id,
                        chunk_index=0,
                        content="Embedding not generated yet",
                        embedding=None,
                    ),
                ]
            )

        response = await client.post(
            "/rag/search",
            json={
                "query": "Find something relevant",
                "top_k": 10,
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert data["top_k"] == 10
        assert [item["filename"] for item in data["results"]] == [
            "exact-match.txt",
            "close-match.txt",
            "unrelated.txt",
        ]
        assert data["results"][0]["content"] == "Exact semantic match"
        assert data["results"][0]["chunk_index"] == 0
        assert data["results"][0]["similarity"] == pytest.approx(1.0)
        assert data["results"][1]["similarity"] == pytest.approx(0.8)
        assert data["results"][2]["similarity"] == pytest.approx(-1.0)

        limited_response = await client.post(
            "/rag/search",
            json={
                "query": "Find something relevant",
                "top_k": 2,
            },
        )

        assert limited_response.status_code == 200
        limited_data = limited_response.json()
        assert [item["filename"] for item in limited_data["results"]] == [
            "exact-match.txt",
            "close-match.txt",
        ]

        assert data["results"][0]["chunk_id"]
        assert data["results"][0]["document_id"]
