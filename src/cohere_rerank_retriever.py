"""Cohere Rerank behind the same interface as the local cross-encoder.

Same two-stage shape as `RerankRetriever`, same `top_score` contract — the
only difference is that scoring happens over the network against a larger
model. Having both lets the ablation answer whether the hosted reranker is
worth its latency and per-call cost over the local MiniLM.

Note that the two `top_score` scales are not comparable: Cohere returns a
0-1 relevance probability, the local cross-encoder returns an unbounded
logit. The abstention threshold has to be calibrated per reranker.

Rate limiting: Cohere trial keys allow 10 rerank calls per minute. Calls are
spaced at least COHERE_MIN_INTERVAL_S apart (default 6.5s; set it to 0 with a
production key), and a 429 is retried with backoff. Time spent waiting is
kept OUT of `last_latency_ms` — that dict measures only real work, so the
latency table reports what the reranker costs, not what the trial key costs.
Waiting time is exposed separately as `last_throttle_ms`.
"""

import os
import time

from src.contracts import Chunk, Retriever

try:
    from cohere.errors import TooManyRequestsError
except ImportError:                      # older/newer SDK layouts
    TooManyRequestsError = ()            # catches nothing; 429s propagate

DEFAULT_MODEL = "rerank-english-v3.0"
CANDIDATE_K = 50
DEFAULT_MIN_INTERVAL_S = 6.5             # trial key: 10 calls/min, plus margin
MAX_429_RETRIES = 3


class CohereRerankRetriever:
    """Implements the `Retriever` protocol using the Cohere Rerank API."""

    def __init__(self, base: Retriever, model: str = DEFAULT_MODEL,
                 candidate_k: int = CANDIDATE_K,
                 min_interval_s: float | None = None):
        self.base = base
        self.model_name = model
        self.candidate_k = candidate_k
        self.min_interval_s = (
            float(os.environ.get("COHERE_MIN_INTERVAL_S", DEFAULT_MIN_INTERVAL_S))
            if min_interval_s is None else min_interval_s
        )
        self._client = None
        self._last_call: float = 0.0
        self.top_score: float | None = None
        self.last_scores: list[float] = []
        self.last_latency_ms: dict[str, float] = {}
        self.last_throttle_ms: float = 0.0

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

    def _wait_for_slot(self) -> float:
        """Sleep until the next call is allowed. Returns ms waited."""
        if not self._last_call or self.min_interval_s <= 0:
            return 0.0
        wait = self.min_interval_s - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
            return wait * 1000
        return 0.0

    def _rerank(self, **kwargs):
        """Call the API with throttling and 429 retry.

        Returns (response, api_ms) where api_ms covers only the successful call.
        """
        for attempt in range(MAX_429_RETRIES + 1):
            self.last_throttle_ms += self._wait_for_slot()
            t = time.time()
            try:
                response = self.client.rerank(**kwargs)
                self._last_call = time.time()
                return response, (self._last_call - t) * 1000
            except TooManyRequestsError:
                self._last_call = time.time()
                if attempt == MAX_429_RETRIES:
                    raise
                backoff = 15.0 * (attempt + 1)
                time.sleep(backoff)
                self.last_throttle_ms += backoff * 1000

    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        self.last_throttle_ms = 0.0
        t0 = time.time()
        candidates = self.base.retrieve(query, k=self.candidate_k)
        t1 = time.time()

        if not candidates:
            self.top_score = None
            self.last_scores = []
            self.last_latency_ms = {"retrieve": (t1 - t0) * 1000, "rerank": 0.0}
            return []

        response, api_ms = self._rerank(
            model=self.model_name,
            query=query,
            documents=[c.text for c in candidates],
            top_n=k,
        )
        self.last_latency_ms = {
            "retrieve": (t1 - t0) * 1000,
            "rerank": api_ms,
        }

        # Cohere returns results already sorted, each pointing back at the
        # candidate it scored by list index.
        results = list(response.results)
        self.last_scores = [float(r.relevance_score) for r in results]
        self.top_score = max(self.last_scores) if self.last_scores else None
        return [candidates[r.index] for r in results]
