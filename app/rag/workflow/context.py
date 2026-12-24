from app.rag.retrieval.service import RetrievedChunk
from app.rag.workflow.state import RagWorkflowState


def assemble_context(
    chunks: list[RetrievedChunk],
    max_context_chars: int = 12_000,
) -> str:
    """Format retrieved chunks into a bounded, source-labelled context."""

    if max_context_chars <= 0:
        raise ValueError("max_context_chars must be greater than zero")

    sections = []
    remaining = max_context_chars

    for index, chunk in enumerate(chunks, start=1):
        header = (
            f"[S{index}] Source: {chunk.filename}\n"
            f"Chunk: {chunk.chunk_index}\n"
            f"Similarity: {chunk.similarity:.4f}\n"
            "Content:\n"
        )

        separator = "\n\n"
        available = remaining - len(header) - len(separator)

        if available <= 0:
            break

        content = chunk.content[:available]

        section = header + content
        sections.append(section)

        remaining -= len(section) + len(separator)

        if len(content) < len(chunk.content):
            break

    return "\n\n".join(sections)


def create_context_node(max_context_chars: int = 12_000):
    def context_node(state: RagWorkflowState) -> dict[str, str]:
        context = assemble_context(
            chunks=state.get("retrieved_chunks", []),
            max_context_chars=max_context_chars,
        )

        return {"context": context}

    return context_node
