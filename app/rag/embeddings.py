from functools import cached_property

from sentence_transformers import SentenceTransformer

from app.core.config import settings

EMBEDDING_DIMENSION = 384


class EmbeddingService:
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
    ):
        self.model_name = model_name or settings.embedding_model
        self.device = device or settings.embedding_device

    @cached_property
    def model(self) -> SentenceTransformer:
        """Load the model lazily, only when first needed."""
        return SentenceTransformer(
            self.model_name,
            device=self.device,
        )

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for a single text."""
        if not text.strip():
            raise ValueError("Input text cannot be empty")

        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        if len(embedding) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected {EMBEDDING_DIMENSION} dimensions, got {len(embedding)}"
            )

        return embedding.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Input texts cannot contain empty strings")

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        if embeddings.shape[1] != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected {EMBEDDING_DIMENSION} dimensions, got {embeddings.shape[1]}"
            )

        return embeddings.tolist()
