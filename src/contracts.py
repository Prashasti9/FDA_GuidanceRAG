from dataclasses import dataclass
from typing import Protocol, Literal

# The retrieval stacks the pipeline can run. Defined here rather than in
# config.py so that `Answer` can be typed against it without a circular
# import; src/config.py resolves and builds them.
RetrievalMode = Literal["vector", "hybrid", "hybrid_rerank", "hybrid_rerank_cohere"]


@dataclass(frozen=True)
class Chunk:
    id: str          # f"{source}::p{page}::c{idx}"
    text: str
    source: str      # e.g. "ICH-Q7-Good-Manufacturing-Practice.pdf"
    page: int
    section: str     # nearest heading above the chunk
    url: str         # FDA landing page, for clickable citations


@dataclass
class Answer:
    text: str
    citations: list[int]        # indices into `contexts`
    contexts: list[Chunk]
    abstained: bool
    prompt_version: str
    retrieval_config: RetrievalMode
    latency_ms: dict[str, float]   # {"retrieve":..., "rerank":..., "generate":...}
    usage: dict[str, int]          # token counts
    # Cross-encoder score of the best-ranked chunk; None unless reranking ran.
    # Day 2 calibrates the abstention threshold on this.
    retrieval_score: float | None = None


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        ...
