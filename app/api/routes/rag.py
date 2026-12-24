from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_db_session
from app.api.schemas.rag import (
    RagSearchRequest,
    RagSearchResponse,
    RetrievedChunkResponse,
)

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("/search", response_model=RagSearchResponse)
async def search_documents(
    payload: RagSearchRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> RagSearchResponse:
    # Read-only: the session closes without writing.
    results = await request.app.state.retrieval_service.search(
        session=session,
        query=payload.query,
        top_k=payload.top_k,
    )

    return RagSearchResponse(
        query=payload.query,
        top_k=payload.top_k,
        results=[
            RetrievedChunkResponse(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                filename=item.filename,
                chunk_index=item.chunk_index,
                content=item.content,
                similarity=item.similarity,
            )
            for item in results
        ],
    )
