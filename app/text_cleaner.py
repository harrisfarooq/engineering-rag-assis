import re

from app.document_loader import DocumentPage


def clean_text(text: str) -> str:
    """
    Clean PDF-extracted text while preserving paragraph boundaries.
    """
    text = text.replace("\u00a0", " ")

    # Repair words split across lines, such as:
    # "hydrosta-\ntic" -> "hydrostatic"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Replace single line breaks with spaces.
    # Double line breaks are retained as paragraph separators.
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    # Normalise repeated spaces and tabs.
    text = re.sub(r"[ \t]+", " ", text)

    # Normalise excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_pages(pages: list[DocumentPage]) -> list[DocumentPage]:
    """Clean the extracted text while retaining page metadata."""
    cleaned_pages: list[DocumentPage] = []

    for page in pages:
        cleaned = clean_text(page.text)

        if not cleaned:
            continue

        cleaned_pages.append(
            DocumentPage(
                text=cleaned,
                source=page.source,
                page_number=page.page_number,
            )
        )

    return cleaned_pages
