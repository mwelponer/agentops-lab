from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_db_session
from app.api.schemas.documents import (
    IngestDocumentRequest,
    IngestDocumentResponse,
)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    response_model=IngestDocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_document(
    payload: IngestDocumentRequest,
    response: Response,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> IngestDocumentResponse:
    async with (
        session.begin()
    ):  # session.begin() commits only after the service completes successfully.
        # If an exception occurs, SQLAlchemy rolls back the transaction
        result = await request.app.state.ingestion_service.ingest_text(
            session=session,
            filename=payload.filename,
            content=payload.content,
        )

    if result.duplicate:
        response.status_code = status.HTTP_200_OK

    return IngestDocumentResponse(
        document_id=result.document_id,
        filename=result.filename,
        chunk_count=result.chunk_count,
        status=result.status,
        duplicate=result.duplicate,
    )
