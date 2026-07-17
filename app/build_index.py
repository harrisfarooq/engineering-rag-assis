from app.chunker import create_chunks
from app.document_loader import load_pdf_directory
from app.embeddings import EmbeddingModel
from app.text_cleaner import clean_pages
from app.vector_store import FAISSVectorStore


def main() -> None:
    pages = load_pdf_directory("data/pdfs")
    cleaned_pages = clean_pages(pages)

    chunks = create_chunks(
        cleaned_pages,
        chunk_size=300,
        chunk_overlap=100,
    )

    print(f"Created {len(chunks)} chunks")

    embedding_model = EmbeddingModel()

    embeddings = embedding_model.encode(
        [chunk.text for chunk in chunks]
    )

    vector_store = FAISSVectorStore()
    vector_store.build(embeddings, chunks)
    vector_store.save("data/index")

    print("FAISS index saved to data/index")


if __name__ == "__main__":
    main()
