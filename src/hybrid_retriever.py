"""Hybrid retrieval: weighted Reciprocal Rank Fusion over vector + BM25.

Fusing on *rank* rather than raw score sidesteps the fact that cosine
similarity (roughly 0-1, bunched near the top) and BM25 (unbounded, corpus
dependent) are not on a comparable scale — normalizing them against each
other requires a calibration we do not have. RRF only needs the orderings.

    score(chunk) = sum over retrievers of  weight / (RRF_K + rank)

RRF_K = 60 is the constant from the original Cormack et al. paper; it damps
the influence of the very top rank so that a chunk found by both retrievers
outranks one found first by only one of them.
"""

from src.bm25_retriever import BM25Retriever
from src.contracts import Chunk, Retriever

RRF_K = 60


class HybridRetriever:
    """Implements the `Retriever` protocol by fusing two retrievers' rankings.

    Args:
        vector: dense retriever (semantic similarity).
        bm25: lexical retriever; built from `data/chunks.jsonl` if omitted.
        weights: (vector_weight, bm25_weight).
        fetch_k: candidates pulled from each retriever before fusion. Must be
            >= k; a deeper pool gives fusion something to actually re-order.
    """

    def __init__(self, vector: Retriever, bm25: Retriever | None = None,
                 weights: tuple[float, float] = (0.6, 0.4), fetch_k: int = 50):
        self.vector = vector
        self.bm25 = bm25 if bm25 is not None else BM25Retriever()
        self.weights = weights
        self.fetch_k = fetch_k
        self.last_scores: list[float] = []

    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        pool = max(self.fetch_k, k)
        rankings = [
            (self.vector.retrieve(query, k=pool), self.weights[0]),
            (self.bm25.retrieve(query, k=pool), self.weights[1]),
        ]

        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for chunks, weight in rankings:
            for rank, chunk in enumerate(chunks, start=1):
                fused[chunk.id] = fused.get(chunk.id, 0.0) + weight / (RRF_K + rank)
                by_id.setdefault(chunk.id, chunk)

        # Sort by fused score, breaking ties on chunk id so runs are reproducible.
        ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]
        self.last_scores = [score for _, score in ranked]
        return [by_id[chunk_id] for chunk_id, _ in ranked]


if __name__ == "__main__":
    from src.vector_retriever import VectorRetriever

    retriever = HybridRetriever(vector=VectorRetriever())
    query = "What does ICH Q7 require for equipment cleaning documentation?"

    print(f"Query: {query}\n")
    for rank, chunk in enumerate(retriever.retrieve(query, k=5), 1):
        score = retriever.last_scores[rank - 1]
        print(f"{rank}. [{score:.4f}] {chunk.source} p{chunk.page} — {chunk.section}")
