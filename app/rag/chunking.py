import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    index: int
    content: str


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150

SEPARATORS = ["\n\n", "\n", ". ", " "]


def normalize_text(text: str) -> str:
    """Normalize line endings and remove unnecessary whitespace."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def find_split_point(
    text: str,
    start: int,
    end: int,
    min_split_position: int,
) -> int:
    """Find a suitable boundary, preferring paragraphs and sentences."""
    for separator in SEPARATORS:
        position = text.rfind(separator, min_split_position, end)

        if position != -1:
            return position + len(separator)

    return end


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Split text into overlapping chunks while preserving useful boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size"
        )

    normalized = normalize_text(text)

    if not normalized:
        return []

    chunks = []
    start = 0
    text_length = len(normalized)
    min_split_size = chunk_size // 2

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            split_point = find_split_point(
                normalized,
                start,
                end,
                start + min_split_size,
            )
        else:
            split_point = end

        content = normalized[start:split_point].strip()

        if content:
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    content=content,
                )
            )

        if split_point >= text_length:
            break

        next_start = split_point - chunk_overlap

        # Guarantee forward progress, even for unusual input.
        start = max(start + 1, next_start)

    return chunks
