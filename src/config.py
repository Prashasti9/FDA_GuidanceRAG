"""Retrieval configuration flag.

One switch selects which retrieval stack the pipeline runs:

    vector                dense only (ChromaDB + text-embedding-3-small)
    hybrid                weighted RRF over vector + BM25
    hybrid_rerank         hybrid candidates re-ordered by a local cross-encoder
    hybrid_rerank_cohere  same, but re-ordered by the Cohere Rerank API

Set it with the RETRIEVAL_MODE environment variable, or pass `mode=` through
`ask()`. Everything downstream — the answer's `retrieval_config` field, the
Streamlit caption, the Day 2 ablation runner — reads the same values, so a
run can always be traced back to the stack that produced it.

The default is provisional: it is the configuration we expect to win, not one
the evaluation has ranked yet. The Day 2 ablation decides what it should be.
"""

import os
from functools import lru_cache
from typing import get_args

from src.contracts import RetrievalMode, Retriever

RETRIEVAL_MODES: tuple[str, ...] = get_args(RetrievalMode)
DEFAULT_MODE: str = "hybrid_rerank"

# Fusion weights for hybrid modes: (vector, bm25). Tilted toward the dense
# side because most questions are paraphrases rather than exact lookups; BM25
# is there to rescue the keyword cases. Day 2 can sweep this.
HYBRID_WEIGHTS = (0.6, 0.4)
# Candidates each stage sees before the next one narrows them.
FETCH_K = 50
CANDIDATE_K = 50


def resolve_mode(mode: str | None = None) -> str:
    """Explicit argument > RETRIEVAL_MODE env var > DEFAULT_MODE."""
    resolved = mode or os.environ.get("RETRIEVAL_MODE") or DEFAULT_MODE
    if resolved not in RETRIEVAL_MODES:
        raise ValueError(
            f"Unknown retrieval mode {resolved!r}. "
            f"Expected one of: {', '.join(RETRIEVAL_MODES)}"
        )
    return resolved


@lru_cache(maxsize=None)
def get_retriever(mode: str | None = None) -> Retriever:
    """Build (and cache) the retriever stack for `mode`.

    Cached because every stack does real setup work — a Chroma connection, a
    BM25 index over 2k chunks, a cross-encoder checkpoint — that should happen
    once per process, not once per question.
    """
    resolved = resolve_mode(mode)

    from src.vector_retriever import VectorRetriever
    retriever: Retriever = VectorRetriever()

    if resolved != "vector":
        from src.hybrid_retriever import HybridRetriever
        retriever = HybridRetriever(
            vector=retriever, weights=HYBRID_WEIGHTS, fetch_k=FETCH_K
        )

    if resolved == "hybrid_rerank":
        from src.rerank_retriever import RerankRetriever
        retriever = RerankRetriever(base=retriever, candidate_k=CANDIDATE_K)
    elif resolved == "hybrid_rerank_cohere":
        from src.cohere_rerank_retriever import CohereRerankRetriever
        retriever = CohereRerankRetriever(base=retriever, candidate_k=CANDIDATE_K)

    return retriever


if __name__ == "__main__":
    print(f"RETRIEVAL_MODE env : {os.environ.get('RETRIEVAL_MODE', '(unset)')}")
    print(f"Resolved mode      : {resolve_mode()}")
    print(f"Available modes    : {', '.join(RETRIEVAL_MODES)}")
