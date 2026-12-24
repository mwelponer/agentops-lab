from uuid import uuid4

import pytest

from app.rag.retrieval.service import RetrievedChunk
from app.rag.workflow.retrieval import create_retrieval_node


class FakeRetrievalService:
    def __init__(self, chunks):
        self.chunks = chunks
        self.received_session = None
        self.received_query = None
        self.received_top_k = None

    async def search(self, session, query, top_k):
        self.received_session = session
        self.received_query = query
        self.received_top_k = top_k
        return self.chunks


@pytest.mark.asyncio
async def test_retrieval_node_returns_chunks():
    chunks = [
        RetrievedChunk(
            chunk_id=uuid4(),
            document_id=uuid4(),
            filename="photogrammetry.pdf",
            chunk_index=0,
            content="Photogrammetry reconstructs 3D geometry from images.",
            similarity=0.92,
        )
    ]

    session = object()
    service = FakeRetrievalService(chunks)

    node = create_retrieval_node(
        retrieval_service=service,
        session=session,
    )

    state = {
        "question": "What is photogrammetry?",
        "top_k": 5,
    }

    result = await node(state)

    assert result == {"retrieved_chunks": chunks}
    assert service.received_session is session
    assert service.received_query == "What is photogrammetry?"
    assert service.received_top_k == 5


@pytest.mark.asyncio
async def test_retrieval_node_handles_no_results():
    service = FakeRetrievalService(chunks=[])
    session = object()

    node = create_retrieval_node(service, session)

    state = {
        "question": "Unknown topic",
        "top_k": 5,
    }

    result = await node(state)

    assert result == {"retrieved_chunks": []}
