from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import settings
from app.db.models import Document, DocumentChunk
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


@pytest.mark.asyncio
async def test_retrieval_ranks_chunks_by_cosine_similarity():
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

            try:
                async with session_factory() as session:
                    async with session.begin():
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

                    service = RetrievalService(FakeEmbeddingService())

                    results = await service.search(
                        session=session,
                        query="Find something relevant",
                        top_k=10,
                    )

                    assert len(results) == 3

                    assert results[0].filename == "exact-match.txt"
                    assert results[1].filename == "close-match.txt"
                    assert results[2].filename == "unrelated.txt"

                    assert results[0].similarity == pytest.approx(1.0)
                    assert results[1].similarity == pytest.approx(0.8)
                    assert results[2].similarity == pytest.approx(-1.0)

                    limited_results = await service.search(
                        session=session,
                        query="Find something relevant",
                        top_k=2,
                    )

                    assert len(limited_results) == 2
                    assert limited_results[0].filename == "exact-match.txt"

            finally:
                await transaction.rollback()

    finally:
        await engine.dispose()
