import pytest

from app.rag.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_text,
    normalize_text,
)


def test_normalize_text():
    text = "Hello\r\n\r\n\r\nWorld\t\t!"
    result = normalize_text(text)

    assert result == "Hello\n\nWorld !"


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_short_text_returns_single_chunk():
    text = "This is a short document."

    chunks = chunk_text(text)

    assert len(chunks) == 1
    assert chunks[0].content == text
    assert chunks[0].index == 0


def test_long_text_is_split_into_multiple_chunks():
    text = "A" * 2500

    chunks = chunk_text(
        text,
        chunk_size=1000,
        chunk_overlap=150,
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 1000 for chunk in chunks)


def test_chunk_indices_are_sequential():
    text = "A" * 2500

    chunks = chunk_text(text)

    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_overlap_preserves_shared_content():
    text = "A" * 2500

    chunks = chunk_text(
        text,
        chunk_size=1000,
        chunk_overlap=150,
    )

    assert chunks[0].content[-150:] == chunks[1].content[:150]


def test_default_parameters():
    assert DEFAULT_CHUNK_SIZE == 1000
    assert DEFAULT_CHUNK_OVERLAP == 150


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-1, 0),
        (100, 100),
        (100, 150),
        (100, -1),
    ],
)
def test_invalid_parameters(chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        chunk_text(
            "Some text",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
