from dataclasses import dataclass
from pathlib import Path

import fitz


@dataclass
class DocumentPage:
    """Text and metadata extracted from one PDF page."""

    text: str
    source: str
    page_number: int


def load_pdf(pdf_path: str | Path) -> list[DocumentPage]:
    """
    Extract text from every page of a PDF.

    Parameters
    ----------
    pdf_path:
        Path to the PDF file.

    Returns
    -------
    list[DocumentPage]
        One DocumentPage object per non-empty PDF page.
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF does not exist: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, received: {pdf_path.name}")

    pages: list[DocumentPage] = []

    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            text = page.get_text("text").strip()

            if not text:
                continue

            pages.append(
                DocumentPage(
                    text=text,
                    source=pdf_path.name,
                    page_number=page_index + 1,
                )
            )

    return pages


def load_pdf_directory(directory: str | Path) -> list[DocumentPage]:
    """
    Load all PDFs from a directory.

    Parameters
    ----------
    directory:
        Directory containing PDF files.
    """
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {directory}")

    all_pages: list[DocumentPage] = []

    for pdf_file in pdf_files:
        print(f"Loading: {pdf_file.name}")
        pages = load_pdf(pdf_file)
        all_pages.extend(pages)

        print(f"  Extracted {len(pages)} non-empty pages")

    return all_pages
