import asyncio
import hashlib
from dataclasses import dataclass
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import Document, DocumentChunk
from app.rag.chunking import chunk_text
from app.rag.embeddings import EmbeddingService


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

        # Fast path: avoid chunking and embedding an existing document.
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

        chunks = chunk_text(content)

        if not chunks:
            raise ValueError("Document produced no chunks")

        # Run CPU-intensive embedding inference outside the event loop.
        embeddings = await asyncio.to_thread(
            self.embedding_service.embed_documents,
            [chunk.content for chunk in chunks],
        )

        # Atomically claim this content hash. The unique constraint on
        # documents.content_hash handles simultaneous ingestion requests.
        document_id = uuid4()

        statement = (
            pg_insert(Document)
            .values(
                id=document_id,
                filename=filename,
                content_hash=content_hash,
                status="completed",
            )
            .on_conflict_do_nothing(index_elements=[Document.content_hash])
            .returning(Document.id)
        )

        inserted_id = await session.scalar(statement)

        if inserted_id is None:
            # Another request inserted this document while we were
            # preparing its embeddings. Return that existing document.
            existing = await session.scalar(
                select(Document)
                .options(selectinload(Document.chunks))
                .where(Document.content_hash == content_hash)
            )

            if existing is None:
                raise RuntimeError(
                    "Document conflict detected, but existing "
                    "document could not be retrieved"
                )

            return IngestionResult(
                document_id=existing.id,
                filename=existing.filename,
                chunk_count=len(existing.chunks),
                status=existing.status,
                duplicate=True,
            )

        document_chunks = [
            DocumentChunk(
                document_id=document_id,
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
            document_id=document_id,
            filename=filename,
            chunk_count=len(document_chunks),
            status="completed",
        )
