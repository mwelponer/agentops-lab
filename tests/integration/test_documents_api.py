from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.api.dependencies import get_db_session
from app.core.config import settings
from app.main import app
from app.rag.ingestion.service import IngestionService


class FakeEmbeddingService:
    """Deterministic embeddings for API integration tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]


@pytest.mark.asyncio
async def test_document_ingestion_api():
    engine = create_async_engine(settings.database_url)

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
                app.state.ingestion_service = IngestionService(
                    FakeEmbeddingService()
                )

                async with AsyncClient(
                    transport=ASGITransport(app=app),
                    base_url="http://test",
                ) as client:
                    # Empty content should be rejected by validation.
                    invalid_response = await client.post(
                        "/documents",
                        json={
                            "filename": "empty.txt",
                            "content": "   ",
                        },
                    )

                    assert invalid_response.status_code == 422

                    # Use unique content so previous manual tests
                    # cannot affect this test.
                    content = (
                        f"AgentOps API integration test {uuid4()}. "
                    ) * 50

                    payload = {
                        "filename": "api-test.txt",
                        "content": content,
                    }

                    # First submission creates the document.
                    first_response = await client.post(
                        "/documents",
                        json=payload,
                    )

                    assert first_response.status_code == 201

                    first_data = first_response.json()

                    assert first_data["duplicate"] is False
                    assert first_data["status"] == "completed"
                    assert first_data["chunk_count"] > 0

                    # Second submission returns the existing document.
                    second_response = await client.post(
                        "/documents",
                        json=payload,
                    )

                    assert second_response.status_code == 200

                    second_data = second_response.json()

                    assert second_data["duplicate"] is True
                    assert (
                        second_data["document_id"]
                        == first_data["document_id"]
                    )
                    assert (
                        second_data["chunk_count"]
                        == first_data["chunk_count"]
                    )
        finally:
            app.dependency_overrides.pop(get_db_session, None)
            await transaction.rollback()

    await engine.dispose()
