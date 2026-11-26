"""Cohere Rerank behind the same interface as the local cross-encoder.

Same two-stage shape as `RerankRetriever`, same `top_score` contract — the
only difference is that scoring happens over the network against a larger
model. Having both lets the ablation answer whether the hosted reranker is
worth its latency and per-call cost over the local MiniLM.

Note that the two `top_score` scales are not comparable: Cohere returns a
0-1 relevance probability, the local cross-encoder returns an unbounded
logit. The abstention threshold has to be calibrated per reranker.
"""

import os
import time

from src.contracts import Chunk, Retriever

DEFAULT_MODEL = "rerank-english-v3.0"
CANDIDATE_K = 50


class CohereRerankRetriever:
    """Implements the `Retriever` protocol using the Cohere Rerank API."""

    def __init__(self, base: Retriever, model: str = DEFAULT_MODEL,
                 candidate_k: int = CANDIDATE_K):
        self.base = base
        self.model_name = model
        self.candidate_k = candidate_k
        self._client = None
        self.top_score: float | None = None
        self.last_scores: list[float] = []
        self.last_latency_ms: dict[str, float] = {}

    @property
    def client(self):
        if self._client is None:
            if not os.environ.get("COHERE_API_KEY"):
                raise RuntimeError(
                    "COHERE_API_KEY is not set. Add it to .env, or use "
                    "RETRIEVAL_MODE=hybrid_rerank for the local cross-encoder."
                )
            import cohere
            self._client = cohere.ClientV2()
        return self._client

    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        t0 = time.time()
        candidates = self.base.retrieve(query, k=self.candidate_k)
        t1 = time.time()

        if not candidates:
            self.top_score = None
            self.last_scores = []
            self.last_latency_ms = {"retrieve": (t1 - t0) * 1000, "rerank": 0.0}
            return []

        response = self.client.rerank(
            model=self.model_name,
            query=query,
            documents=[c.text for c in candidates],
            top_n=k,
        )
        self.last_latency_ms = {
            "retrieve": (t1 - t0) * 1000,
            "rerank": (time.time() - t1) * 1000,
        }

        # Cohere returns results already sorted, each pointing back at the
        # candidate it scored by list index.
        results = list(response.results)
        self.last_scores = [float(r.relevance_score) for r in results]
        self.top_score = max(self.last_scores) if self.last_scores else None
        return [candidates[r.index] for r in results]
