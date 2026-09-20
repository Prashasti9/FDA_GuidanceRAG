"""Cross-encoder reranking on top of any base retriever.

Bi-encoders (what the vector index uses) embed the query and the chunk
separately, so the model never sees them together. A cross-encoder scores the
*pair*, which is far more accurate but far too slow to run over the whole
corpus — hence the two-stage shape: cheap retriever proposes ~50 candidates,
cross-encoder re-orders them, top k survive.

`top_score` is kept after every call: it is the cross-encoder's confidence in
the single best chunk, which is the signal Day 2 calibrates an abstention
threshold on.
"""

import os
import time

from src.contracts import Chunk, Retriever

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_K = 50


class RerankRetriever:
    """Implements the `Retriever` protocol by reranking a base retriever's pool.

    Args:
        base: retriever that proposes candidates.
        model: HuggingFace cross-encoder id.
        candidate_k: how many candidates to rerank. Bigger = better recall
            ceiling, linearly more cross-encoder work.
    """

    def __init__(self, base: Retriever, model: str = DEFAULT_MODEL,
                 candidate_k: int = CANDIDATE_K):
        self.base = base
        self.model_name = model
        self.candidate_k = candidate_k
        self._ce = None
        self.top_score: float | None = None
        self.last_scores: list[float] = []
        # Split so the ablation table can price reranking separately from the
        # retrieval it sits on top of.
        self.last_latency_ms: dict[str, float] = {}

    @property
    def ce(self):
        """Load the cross-encoder on first use — it costs a few seconds and a
        few hundred MB, so importing this module should not pay for it."""
        if self._ce is None:
            from sentence_transformers import CrossEncoder
            try:
                self._ce = CrossEncoder(self.model_name)
            except Exception as e:
                raise RuntimeError(
                    f"Could not load cross-encoder {self.model_name!r} ({e}). "
                    "The first run downloads it from HuggingFace and caches it "
                    "under ~/.cache/huggingface. Without network access, run "
                    "with RETRIEVAL_MODE=hybrid to skip reranking."
                ) from e
        return self._ce

    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        t0 = time.time()
        candidates = self.base.retrieve(query, k=self.candidate_k)
        t1 = time.time()

        if not candidates:
            self.top_score = None
            self.last_scores = []
            self.last_latency_ms = {"retrieve": (t1 - t0) * 1000, "rerank": 0.0}
            return []

        scores = [float(s) for s in self.ce.predict([(query, c.text) for c in candidates])]
        self.last_latency_ms = {
            "retrieve": (t1 - t0) * 1000,
            "rerank": (time.time() - t1) * 1000,
        }

        # Sort on score alone; zip'd Chunks are not comparable, so a tie must
        # never fall through to comparing the second element.
        ranked = [c for _, c in sorted(zip(scores, candidates), key=lambda pair: -pair[0])]

        self.top_score = max(scores)                    # <- abstention signal (Day 2)
        self.last_scores = sorted(scores, reverse=True)[:k]
        return ranked[:k]


if __name__ == "__main__":
    from src.bm25_retriever import BM25Retriever

    # BM25 base so this demo runs without an OpenAI key; the real pipeline
    # reranks the hybrid retriever.
    retriever = RerankRetriever(base=BM25Retriever())
    query = os.environ.get("QUERY", "What must be documented for equipment cleaning?")

    print(f"Query: {query}\n")
    for rank, chunk in enumerate(retriever.retrieve(query, k=5), 1):
        print(f"{rank}. [{retriever.last_scores[rank - 1]:+.3f}] "
              f"{chunk.source} p{chunk.page} — {chunk.text[:80]!r}")
    print(f"\ntop_score = {retriever.top_score:+.3f}")
