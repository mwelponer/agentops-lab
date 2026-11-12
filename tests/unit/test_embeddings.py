import numpy as np
import pytest

from app.rag.embeddings import EMBEDDING_DIMENSION, EmbeddingService


@pytest.fixture(scope="module")
def embedding_service():
    return EmbeddingService()


def test_embed_text_returns_384_dimensions(embedding_service):
    embedding = embedding_service.embed_text("How do I reset my password?")

    assert len(embedding) == EMBEDDING_DIMENSION


def test_embedding_is_normalized(embedding_service):
    embedding = embedding_service.embed_text("This is a test sentence.")

    norm = np.linalg.norm(embedding)

    assert norm == pytest.approx(1.0, abs=1e-5)


def test_embed_documents_returns_correct_count(embedding_service):
    texts = [
        "How do I reset my password?",
        "I forgot my login credentials.",
        "The weather is beautiful today.",
    ]

    embeddings = embedding_service.embed_documents(texts)

    assert len(embeddings) == len(texts)
    assert all(len(item) == EMBEDDING_DIMENSION for item in embeddings)


def test_empty_text_raises_error(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.embed_text("   ")


def test_empty_document_list_returns_empty_list(embedding_service):
    assert embedding_service.embed_documents([]) == []
