import pytest

from app.rag.retrieval.service import RetrievalService


class FakeEmbeddingService:
    def embed_text(self, text: str) -> list[float]:
        return [0.1] * 384


@pytest.fixture
def retrieval_service():
    return RetrievalService(FakeEmbeddingService())


@pytest.mark.asyncio
async def test_search_rejects_empty_query(retrieval_service):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        await retrieval_service.search(
            session=None,
            query="   ",
        )


@pytest.mark.asyncio
async def test_search_rejects_invalid_top_k(retrieval_service):
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        await retrieval_service.search(
            session=None,
            query="test query",
            top_k=0,
        )
