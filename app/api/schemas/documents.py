from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class IngestDocumentRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=False)

    filename: str = Field(min_length=1, max_length=512)
    content: str = Field(min_length=1)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Filename cannot be empty")

        return value

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Document content cannot be empty")

        return value


class IngestDocumentResponse(BaseModel):
    document_id: UUID
    filename: str
    chunk_count: int
    status: str
    duplicate: bool
