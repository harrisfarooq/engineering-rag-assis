from app.chunker import create_chunks
from app.document_loader import load_pdf_directory
from app.text_cleaner import clean_pages


def main() -> None:
    pages = load_pdf_directory("data/pdfs")
    cleaned_pages = clean_pages(pages)

    chunks = create_chunks(
        cleaned_pages,
        chunk_size=800,
        chunk_overlap=150,
    )

    print()
    print(f"Pages loaded: {len(pages)}")
    print(f"Clean pages: {len(cleaned_pages)}")
    print(f"Chunks created: {len(chunks)}")

    print("\nFirst chunk:")
    print("-" * 80)

    if chunks:
        first_chunk = chunks[0]

        print(f"Chunk ID: {first_chunk.chunk_id}")
        print(f"Source: {first_chunk.source}")
        print(f"Page: {first_chunk.page_number}")
        print()
        print(first_chunk.text)


if __name__ == "__main__":
    main()
