"""Tests for the retrieval stacks and the RETRIEVAL_MODE flag.

These run offline: BM25 is exercised on a hand-built chunk list, and the
hybrid/rerank layers are driven by stub retrievers and a stub cross-encoder,
so no OpenAI key, Chroma index, or model download is involved.
"""

import pytest

from src.bm25_retriever import BM25Retriever, tokenize
from src.cohere_rerank_retriever import CohereRerankRetriever
from src.config import RETRIEVAL_MODES, resolve_mode
from src.contracts import Chunk
from src.hybrid_retriever import RRF_K, HybridRetriever
from src.rerank_retriever import RerankRetriever


def make_chunk(chunk_id: str, text: str = "") -> Chunk:
    return Chunk(id=chunk_id, text=text or chunk_id, source="fda_1.pdf",
                 page=1, section="I. INTRODUCTION", url="https://example.invalid")


class StubRetriever:
    """Returns a fixed ranking, and records the k it was asked for."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.requested_k: int | None = None

    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        self.requested_k = k
        return self.chunks[:k]


class StubCrossEncoder:
    def __init__(self, scores: list[float]):
        self.scores = scores
        self.pairs = None

    def predict(self, pairs):
        self.pairs = list(pairs)
        return self.scores[:len(self.pairs)]


class StubCohereClient:
    """Mimics the shape the Cohere Rerank response is read for: results
    already sorted, each carrying the candidate's list index and a score."""

    class _Result:
        def __init__(self, index, relevance_score):
            self.index = index
            self.relevance_score = relevance_score

    class _Response:
        def __init__(self, results):
            self.results = results

    def __init__(self, ranking: list[tuple[int, float]]):
        self.ranking = ranking
        self.call_kwargs = None

    def rerank(self, **kwargs):
        self.call_kwargs = kwargs
        results = [self._Result(i, s) for i, s in self.ranking][:kwargs["top_n"]]
        return self._Response(results)


# --- BM25 ------------------------------------------------------------------

def test_tokenize_keeps_exact_terms_and_section_numbers():
    assert tokenize("ICH Q7") == ["ich", "q7"]
    assert "211.100" in tokenize("See 21 CFR 211.100 for details")


def test_bm25_ranks_exact_term_match_first():
    chunks = [
        make_chunk("c1", "Stability testing of drug substances and drug products."),
        make_chunk("c2", "ICH Q7 describes good manufacturing practice for APIs."),
        make_chunk("c3", "Container closure system integrity testing."),
    ]
    results = BM25Retriever(chunks=chunks).retrieve("ICH Q7", k=2)
    assert results[0].id == "c2"
    assert len(results) == 2


def test_bm25_records_scores_for_returned_chunks():
    chunks = [make_chunk("c1", "equipment cleaning validation"), make_chunk("c2", "labeling")]
    retriever = BM25Retriever(chunks=chunks)
    retriever.retrieve("equipment cleaning", k=2)
    assert len(retriever.last_scores) == 2
    assert retriever.last_scores[0] >= retriever.last_scores[1]


# --- Hybrid fusion ---------------------------------------------------------

def test_hybrid_prefers_chunk_found_by_both_retrievers():
    shared = make_chunk("shared")
    vector = StubRetriever([make_chunk("v_only"), shared])
    bm25 = StubRetriever([make_chunk("b_only"), shared])

    results = HybridRetriever(vector=vector, bm25=bm25).retrieve("q", k=3)

    # `shared` is second on both lists, so its two contributions outweigh
    # either first-place chunk's single one.
    assert results[0].id == "shared"
    assert {c.id for c in results} == {"shared", "v_only", "b_only"}


def test_hybrid_weights_break_a_symmetric_tie():
    vector = StubRetriever([make_chunk("v_top")])
    bm25 = StubRetriever([make_chunk("b_top")])

    vector_heavy = HybridRetriever(vector=vector, bm25=bm25, weights=(0.9, 0.1))
    assert vector_heavy.retrieve("q", k=2)[0].id == "v_top"

    bm25_heavy = HybridRetriever(vector=StubRetriever([make_chunk("v_top")]),
                                 bm25=StubRetriever([make_chunk("b_top")]),
                                 weights=(0.1, 0.9))
    assert bm25_heavy.retrieve("q", k=2)[0].id == "b_top"


def test_hybrid_fuses_on_rank_not_raw_score():
    """A chunk ranked first by one retriever gets the same RRF contribution
    regardless of how large or small that retriever's raw scores are."""
    vector = StubRetriever([make_chunk("a"), make_chunk("b")])
    bm25 = StubRetriever([make_chunk("b"), make_chunk("a")])
    hybrid = HybridRetriever(vector=vector, bm25=bm25, weights=(0.5, 0.5))

    hybrid.retrieve("q", k=2)
    expected = 0.5 / (RRF_K + 1) + 0.5 / (RRF_K + 2)
    assert hybrid.last_scores == pytest.approx([expected, expected])


def test_hybrid_pulls_a_deep_candidate_pool_from_each_retriever():
    vector = StubRetriever([make_chunk(f"v{i}") for i in range(80)])
    bm25 = StubRetriever([make_chunk(f"b{i}") for i in range(80)])

    hybrid = HybridRetriever(vector=vector, bm25=bm25, fetch_k=50)
    assert len(hybrid.retrieve("q", k=5)) == 5
    assert vector.requested_k == 50
    assert bm25.requested_k == 50


def test_hybrid_pool_never_shrinks_below_k():
    vector = StubRetriever([make_chunk(f"v{i}") for i in range(20)])
    bm25 = StubRetriever([make_chunk(f"b{i}") for i in range(20)])

    HybridRetriever(vector=vector, bm25=bm25, fetch_k=5).retrieve("q", k=10)
    assert vector.requested_k == 10


# --- Cross-encoder reranking ----------------------------------------------

def test_rerank_reorders_by_cross_encoder_score():
    base = StubRetriever([make_chunk("c1"), make_chunk("c2"), make_chunk("c3")])
    retriever = RerankRetriever(base=base)
    retriever._ce = StubCrossEncoder([0.1, 9.0, 3.0])

    results = retriever.retrieve("q", k=2)
    assert [c.id for c in results] == ["c2", "c3"]


def test_rerank_keeps_top_score_as_abstention_signal():
    base = StubRetriever([make_chunk("c1"), make_chunk("c2")])
    retriever = RerankRetriever(base=base)
    retriever._ce = StubCrossEncoder([-4.5, -11.0])

    retriever.retrieve("what is the treatment for a broken arm?", k=1)
    assert retriever.top_score == pytest.approx(-4.5)


def test_rerank_survives_tied_scores():
    """Sorting must key on the score alone — Chunks are not comparable, so a
    tie that falls through to the second tuple element would raise."""
    base = StubRetriever([make_chunk("c1"), make_chunk("c2")])
    retriever = RerankRetriever(base=base)
    retriever._ce = StubCrossEncoder([1.0, 1.0])

    assert len(retriever.retrieve("q", k=2)) == 2


def test_rerank_asks_its_base_for_a_deep_candidate_pool():
    base = StubRetriever([make_chunk(f"c{i}") for i in range(60)])
    retriever = RerankRetriever(base=base, candidate_k=50)
    retriever._ce = StubCrossEncoder([float(i) for i in range(50)])

    retriever.retrieve("q", k=5)
    assert base.requested_k == 50
    assert len(retriever._ce.pairs) == 50


def test_rerank_handles_an_empty_candidate_pool():
    retriever = RerankRetriever(base=StubRetriever([]))
    retriever._ce = StubCrossEncoder([])

    assert retriever.retrieve("q", k=5) == []
    assert retriever.top_score is None


def test_rerank_times_retrieval_and_reranking_separately():
    base = StubRetriever([make_chunk("c1")])
    retriever = RerankRetriever(base=base)
    retriever._ce = StubCrossEncoder([1.0])

    retriever.retrieve("q", k=1)
    assert set(retriever.last_latency_ms) == {"retrieve", "rerank"}


# --- Cohere reranking (same interface as the local cross-encoder) ----------

def test_cohere_rerank_maps_results_back_to_candidates():
    base = StubRetriever([make_chunk("c1"), make_chunk("c2"), make_chunk("c3")])
    retriever = CohereRerankRetriever(base=base)
    retriever._client = StubCohereClient([(2, 0.91), (0, 0.44), (1, 0.05)])

    results = retriever.retrieve("q", k=2)
    assert [c.id for c in results] == ["c3", "c1"]
    assert retriever.top_score == pytest.approx(0.91)


def test_cohere_rerank_requests_only_the_top_k():
    base = StubRetriever([make_chunk(f"c{i}") for i in range(50)])
    retriever = CohereRerankRetriever(base=base, candidate_k=50)
    retriever._client = StubCohereClient([(i, 1.0 - i / 100) for i in range(50)])

    retriever.retrieve("q", k=5)
    assert retriever._client.call_kwargs["top_n"] == 5
    assert len(retriever._client.call_kwargs["documents"]) == 50


def test_cohere_rerank_handles_an_empty_candidate_pool():
    retriever = CohereRerankRetriever(base=StubRetriever([]))
    retriever._client = StubCohereClient([])

    assert retriever.retrieve("q", k=5) == []
    assert retriever.top_score is None


def test_cohere_rerank_explains_a_missing_api_key(monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    retriever = CohereRerankRetriever(base=StubRetriever([make_chunk("c1")]))

    with pytest.raises(RuntimeError, match="COHERE_API_KEY"):
        retriever.retrieve("q", k=1)


# --- RETRIEVAL_MODE flag ---------------------------------------------------

def test_explicit_mode_wins_over_environment(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")
    assert resolve_mode("vector") == "vector"


def test_environment_is_used_when_no_mode_is_passed(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")
    assert resolve_mode() == "hybrid"


def test_unset_environment_falls_back_to_the_default(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_MODE", raising=False)
    assert resolve_mode() in RETRIEVAL_MODES


def test_unknown_mode_is_rejected_by_name():
    with pytest.raises(ValueError, match="hybrid_rereank"):
        resolve_mode("hybrid_rereank")
