from app.embeddings import EmbeddingModel
from app.llm import LocalLLM
from app.vector_store import FAISSVectorStore


def main() -> None:
    embedding_model = EmbeddingModel()

    vector_store = FAISSVectorStore()
    vector_store.load("data/index")

#    print(vector_store.chunks[0].text)

    print(f"Loaded {len(vector_store.chunks)} chunks")

    question = input("Ask a question: ").strip()

    if not question:
        print("No question entered.")
        return

    query_embedding = embedding_model.encode([question])

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=10,
    )


#    print("\nRetrieved chunks:")
#    
#    for rank, (chunk, score) in enumerate(results, start=1):
#        print("=" * 80)
#        print(f"Rank: {rank}")
#        print(f"Score: {score:.4f}")
#        print(f"Source: {chunk.source}, page {chunk.page_number}")
#        print(chunk.text)


    context_parts: list[str] = []

    for rank, (chunk, score) in enumerate(results, start=1):
        context_parts.append(
            f"[Source {rank}: {chunk.source}, page {chunk.page_number}]\n"
            f"{chunk.text}"
        )

    context = "\n\n".join(context_parts)

    llm = LocalLLM()

    answer = llm.generate(
        question=question,
        context=context,
    )

    print("\nAnswer:")
    print(answer)

    print("\nSources:")
    for rank, (chunk, score) in enumerate(results, start=1):
        print(
            f"{rank}. {chunk.source}, page {chunk.page_number}, "
            f"similarity={score:.4f}"
        )


if __name__ == "__main__":
    main()
