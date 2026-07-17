from dataclasses import dataclass

from app.document_loader import DocumentPage


@dataclass
class TextChunk:
    """A searchable text chunk with source metadata."""

    chunk_id: int
    text: str
    source: str
    page_number: int


def split_text_with_overlap(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """
    Split text into character-based chunks with overlap.

    The function attempts to end chunks at a sentence boundary.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = text.strip()

    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        proposed_end = min(start + chunk_size, text_length)
        end = proposed_end

        if proposed_end < text_length:
            search_start = start + chunk_size // 2
            sentence_end = text.rfind(". ", search_start, proposed_end)

            if sentence_end != -1:
                end = sentence_end + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = end - chunk_overlap

        # Ensure that the loop always moves forward.
        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def create_chunks(
    pages: list[DocumentPage],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Create chunks while preserving source and page metadata."""
    chunks: list[TextChunk] = []
    chunk_id = 0

    for page in pages:
        page_chunks = split_text_with_overlap(
            text=page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for text in page_chunks:
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=text,
                    source=page.source,
                    page_number=page.page_number,
                )
            )
            chunk_id += 1

    return chunks
