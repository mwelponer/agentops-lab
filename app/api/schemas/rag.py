from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RagSearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=False)

    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query cannot be empty")

        return value


class RetrievedChunkResponse(BaseModel):
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    content: str
    similarity: float


class RagSearchResponse(BaseModel):
    query: str
    top_k: int
    results: list[RetrievedChunkResponse]
