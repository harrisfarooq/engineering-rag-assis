import pickle
from pathlib import Path

import faiss
import numpy as np

from app.chunker import TextChunk


class FAISSVectorStore:
    def __init__(self) -> None:
        self.index: faiss.Index | None = None
        self.chunks: list[TextChunk] = []

    def build(
        self,
        embeddings: np.ndarray,
        chunks: list[TextChunk],
    ) -> None:
        if len(embeddings) != len(chunks):
            raise ValueError(
                "The number of embeddings must match the number of chunks."
            )

        dimension = embeddings.shape[1]

        # Inner product equals cosine similarity because embeddings are normalised.
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        self.chunks = chunks

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[tuple[TextChunk, float]]:
        if self.index is None:
            raise RuntimeError("The FAISS index has not been built.")

        scores, indices = self.index.search(query_embedding, top_k)

        results: list[tuple[TextChunk, float]] = []

        for index, score in zip(indices[0], scores[0]):
            if index == -1:
                continue

            results.append((self.chunks[index], float(score)))

        return results

    def save(self, directory: str | Path) -> None:
        if self.index is None:
            raise RuntimeError("There is no index to save.")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(directory / "faiss.index"),
        )

        with open(directory / "chunks.pkl", "wb") as file:
            pickle.dump(self.chunks, file)

    def load(self, directory: str | Path) -> None:
        directory = Path(directory)

        self.index = faiss.read_index(
            str(directory / "faiss.index")
        )

        with open(directory / "chunks.pkl", "rb") as file:
            self.chunks = pickle.load(file)
