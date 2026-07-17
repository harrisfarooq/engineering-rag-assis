from sentence_transformers import CrossEncoder

from app.chunker import TextChunk


class Reranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        question: str,
        results: list[tuple[TextChunk, float]],
        top_k: int = 5,
    ) -> list[tuple[TextChunk, float]]:
        if not results:
            return []

        pairs = [
            [question, chunk.text]
            for chunk, _ in results
        ]

        scores = self.model.predict(pairs)

        reranked = [
            (chunk, float(score))
            for (chunk, _), score in zip(results, scores)
        ]

        reranked.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        return reranked[:top_k]
