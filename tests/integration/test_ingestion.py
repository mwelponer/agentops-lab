from uuid import UUID

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import selectinload

from app.core.config import settings
from app.db.models import Document
from app.db.session import create_session_factory
from app.rag.ingestion.service import IngestionService


# avoids downloading or executing the real model during database integration tests.
class FakeEmbeddingService:
    """Deterministic embedding service for integration tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]


@pytest.fixture
def ingestion_service():
    return IngestionService(embedding_service=FakeEmbeddingService())


@pytest.mark.asyncio
async def test_ingest_document_and_detect_duplicate(ingestion_service):
    engine = create_async_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    content = (
        "AgentOps Lab is a platform for building and evaluating "
        "retrieval augmented generation systems. "
    ) * 50

    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()

            try:
                async with (
                    session_factory(
                        bind=connection,
                        join_transaction_mode="create_savepoint",  # allows the test to roll back all database changes,
                        # leaving your development database clean
                    ) as session
                ):
                    async with session.begin():
                        first_result = await ingestion_service.ingest_text(
                            session,
                            filename="test_document.txt",
                            content=content,
                        )

                    assert isinstance(first_result.document_id, UUID)
                    assert first_result.chunk_count > 0
                    assert first_result.status == "completed"
                    assert first_result.duplicate is False

                    async with session.begin():
                        second_result = await ingestion_service.ingest_text(
                            session,
                            filename="test_document.txt",
                            content=content,
                        )

                    assert second_result.document_id == first_result.document_id
                    assert second_result.duplicate is True
                    assert second_result.chunk_count == first_result.chunk_count

                    async with session.begin():
                        document = await session.scalar(
                            select(Document)
                            .options(selectinload(Document.chunks))
                            .where(Document.id == first_result.document_id)
                        )

                        assert document is not None
                        assert len(document.chunks) == first_result.chunk_count
                        assert all(
                            len(chunk.embedding) == 384 for chunk in document.chunks
                        )
            finally:
                await transaction.rollback()
    finally:
        await engine.dispose()
