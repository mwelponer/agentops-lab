import hashlib
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentChunk
from app.rag.chunking import chunk_text
from app.rag.embeddings import EmbeddingService

from sqlalchemy.orm import selectinload
import asyncio


@dataclass(frozen=True)
class IngestionResult:
    document_id: UUID
    filename: str
    chunk_count: int
    status: str
    duplicate: bool = False


class IngestionService:
    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service

    async def ingest_text(
        self,
        session: AsyncSession,
        filename: str,
        content: str,
    ) -> IngestionResult:
        if not filename.strip():
            raise ValueError("Filename cannot be empty")

        if not content.strip():
            raise ValueError("Document content cannot be empty")

        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

        # Check whether this document already exists.
        # existing = await session.scalar(
        #     select(Document).where(
        #         Document.content_hash == content_hash
        #     )
        # )
        existing = await session.scalar(
            select(Document)
            .options(selectinload(Document.chunks))
            .where(Document.content_hash == content_hash)
        )

        if existing is not None:
            return IngestionResult(
                document_id=existing.id,
                filename=existing.filename,
                chunk_count=len(existing.chunks),
                status=existing.status,
                duplicate=True,
            )

        # Split the document into chunks.
        chunks = chunk_text(content)

        if not chunks:
            raise ValueError("Document produced no chunks")

        # Generate all embeddings in one batch.
        # embeddings = self.embedding_service.embed_documents(
        #     [chunk.content for chunk in chunks]
        # )
        embeddings = await asyncio.to_thread(
            self.embedding_service.embed_documents,
            [chunk.content for chunk in chunks],
        )

        # Create the document record.
        document = Document(
            filename=filename,
            content_hash=content_hash,
            status="completed",
        )

        session.add(document)
        await session.flush()

        # Create the corresponding chunk records.
        document_chunks = [
            DocumentChunk(
                document_id=document.id,
                chunk_index=chunk.index,
                content=chunk.content,
                embedding=embedding,
                chunk_metadata={
                    "source_filename": filename,
                },
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]

        session.add_all(document_chunks)
        await session.flush()

        return IngestionResult(
            document_id=document.id,
            filename=filename,
            chunk_count=len(document_chunks),
            status=document.status,
        )
