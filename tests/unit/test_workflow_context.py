import pytest
from uuid import uuid4

from app.rag.retrieval.service import RetrievedChunk
from app.rag.workflow.context import assemble_context, create_context_node


@pytest.fixture
def chunks():
    return [
        RetrievedChunk(
            chunk_id=uuid4(),
            document_id=uuid4(),
            filename="photogrammetry.pdf",
            chunk_index=0,
            content="Photogrammetry reconstructs 3D geometry from images.",
            similarity=0.92,
        ),
        RetrievedChunk(
            chunk_id=uuid4(),
            document_id=uuid4(),
            filename="computer_vision.pdf",
            chunk_index=2,
            content="Computer vision extracts information from images.",
            similarity=0.87,
        ),
    ]


def test_assemble_context_includes_sources(chunks):
    context = assemble_context(chunks)

    assert "[S1]" in context
    assert "[S2]" in context
    assert "photogrammetry.pdf" in context
    assert "computer_vision.pdf" in context


def test_assemble_context_respects_character_limit(chunks):
    context = assemble_context(chunks, max_context_chars=100)

    assert len(context) <= 100


def test_assemble_context_rejects_invalid_limit(chunks):
    with pytest.raises(ValueError):
        assemble_context(chunks, max_context_chars=0)


def test_context_node_returns_context(chunks):
    node = create_context_node()

    result = node(
        {
            "question": "What is photogrammetry?",
            "top_k": 5,
            "retrieved_chunks": chunks,
        }
    )

    assert "[S1]" in result["context"]
    assert "photogrammetry.pdf" in result["context"]


def test_context_node_handles_no_chunks():
    node = create_context_node()

    result = node(
        {
            "question": "What is photogrammetry?",
            "top_k": 5,
        }
    )

    assert result == {"context": ""}
