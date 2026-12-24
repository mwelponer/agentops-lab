from uuid import uuid4

import pytest

from app.llm.schemas import LLMResponse, TokenUsage
from app.rag.retrieval.service import RetrievedChunk
from app.rag.workflow.generation import create_generation_node


class FakeLLMProvider:
    def __init__(self):
        self.received_messages = None
        self.call_count = 0

    async def generate(self, messages, temperature=0.2, max_tokens=None):
        self.call_count += 1
        self.received_messages = messages

        assert temperature == 0.2
        assert max_tokens == 1000

        return LLMResponse(
            content="Photogrammetry reconstructs 3D geometry from images [S1].",
            model="fake-model",
            usage=TokenUsage(
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
            ),
            finish_reason="stop",
        )


@pytest.mark.asyncio
async def test_generation_node_returns_answer_and_usage():
    provider = FakeLLMProvider()
    node = create_generation_node(provider)

    chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename="photogrammetry.pdf",
        chunk_index=0,
        content="Photogrammetry reconstructs 3D geometry from images.",
        similarity=0.92,
    )

    state = {
        "question": "What is photogrammetry?",
        "top_k": 5,
        "retrieved_chunks": [chunk],
        "context": "[S1] Source: photogrammetry.pdf\nContent:\n"
        "Photogrammetry reconstructs 3D geometry from images.",
    }

    result = await node(state)

    assert result["answer"].endswith("[S1].")
    assert result["llm_model"] == "fake-model"
    assert result["llm_usage"].total_tokens == 120
    assert provider.call_count == 1

    assert provider.received_messages[0].role == "system"
    assert "untrusted data" in provider.received_messages[0].content


@pytest.mark.asyncio
async def test_generation_node_skips_llm_when_no_chunks():
    provider = FakeLLMProvider()
    node = create_generation_node(provider)

    state = {
        "question": "What is photogrammetry?",
        "top_k": 5,
        "retrieved_chunks": [],
        "context": "",
    }

    result = await node(state)

    assert "couldn't find relevant information" in result["answer"]
    assert result["llm_usage"].total_tokens == 0
    assert provider.call_count == 0
