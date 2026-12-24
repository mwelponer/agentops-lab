from typing import NotRequired, TypedDict

from app.llm.schemas import TokenUsage
from app.rag.retrieval.service import RetrievedChunk


class RagWorkflowState(TypedDict):
    # Input
    question: str
    top_k: int

    # Retrieval output
    retrieved_chunks: NotRequired[list[RetrievedChunk]]

    # Context assembly output
    context: NotRequired[str]

    # Generation output
    answer: NotRequired[str]
    llm_usage: NotRequired[TokenUsage]
    llm_model: NotRequired[str]

    # Validation output
    validation_passed: NotRequired[bool]
    validation_error: NotRequired[str | None]
