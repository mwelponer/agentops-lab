from collections.abc import Awaitable, Callable

from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.retrieval.service import RetrievalService, RetrievedChunk
from app.rag.workflow.state import RagWorkflowState


def create_retrieval_node(
    retrieval_service: RetrievalService,
    session: AsyncSession,
) -> Callable[
    [RagWorkflowState],
    Awaitable[dict[str, list[RetrievedChunk]]],
]:
    async def retrieval_node(
        state: RagWorkflowState,
    ) -> dict[str, list[RetrievedChunk]]:
        chunks = await retrieval_service.search(
            session=session,
            query=state["question"],
            top_k=state["top_k"],
        )

        return {"retrieved_chunks": chunks}

    return retrieval_node
