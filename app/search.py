from app.embeddings import EmbeddingModel
from app.llm import LocalLLM
from app.vector_store import FAISSVectorStore


embedding_model = EmbeddingModel()

vector_store = FAISSVectorStore()
vector_store.load("data/index")

llm = LocalLLM()


def answer_question(question: str, top_k: int = 10) -> dict:
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    query_embedding = embedding_model.encode([question])

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=top_k,
    )

    context_parts: list[str] = []
    sources: list[dict] = []

    for rank, (chunk, score) in enumerate(results, start=1):
        context_parts.append(
            f"[Source {rank}: {chunk.source}, page {chunk.page_number}]\n"
            f"{chunk.text}"
        )

        sources.append(
            {
                "rank": rank,
                "source": chunk.source,
                "page": chunk.page_number,
                "similarity": float(score),
            }
        )

    context = "\n\n".join(context_parts)

    answer = llm.generate(
        question=question,
        context=context,
    )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }


def main() -> None:
    print(f"Loaded {len(vector_store.chunks)} chunks")

    question = input("Ask a question: ").strip()

    if not question:
        print("No question entered.")
        return

    result = answer_question(question=question, top_k=10)

    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")

    for source in result["sources"]:
        print(
            f'{source["rank"]}. {source["source"]}, '
            f'page {source["page"]}, '
            f'similarity={source["similarity"]:.4f}'
        )


if __name__ == "__main__":
    main()
