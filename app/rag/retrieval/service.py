import asyncio
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentChunk
from app.rag.embeddings import EmbeddingService


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    content: str
    similarity: float


class RetrievalService:
    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service

    async def search(
        self,
        session: AsyncSession,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        # Generate the query embedding without blocking the event loop.
        query_embedding = await asyncio.to_thread(
            self.embedding_service.embed_text,
            query,
        )

        # Compute the distance between the query embedding and the document chunk embeddings:
        # - We don't load every chunk into Python and compare vectors ourselves.
        # PostgreSQL orders the results using pgvector's cosine-distance operator (<=>).
        # pgvector's cosine distance operator is <=>.
        # - Similarity is not a probability. A score of 0.85 means cosine similarity of 0.85,
        # not an 85% probability that the result is relevant.
        distance = DocumentChunk.embedding.cosine_distance(query_embedding)

        statement = (
            select(
                DocumentChunk,
                Document.filename,
                distance.label("distance"),
            )
            .join(
                Document,
                DocumentChunk.document_id == Document.id,
            )
            .where(DocumentChunk.embedding.is_not(None))
            .order_by(distance)
            .limit(top_k)
        )

        result = await session.execute(statement)

        retrieved_chunks = []

        for chunk, filename, chunk_distance in result.all():
            retrieved_chunks.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    filename=filename,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    similarity=1.0 - float(chunk_distance),
                )
            )

        return retrieved_chunks
