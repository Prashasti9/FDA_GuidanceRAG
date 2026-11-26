"""The RETRIEVAL_MODE flag has to survive the trip through the pipeline.

The ablation table is only meaningful if every Answer records the stack that
actually produced it, so these tests drive `ask()` with the retriever and the
LLM call stubbed out and assert on the bookkeeping.
"""

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("openai")

from src.contracts import Chunk  # noqa: E402


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    import src.pipeline as pipeline
    return pipeline


def make_chunk(chunk_id: str) -> Chunk:
    return Chunk(id=chunk_id, text=f"text of {chunk_id}", source="fda_1.pdf",
                 page=1, section="I. INTRODUCTION", url="https://example.invalid")


class StubRetriever:
    def __init__(self, top_score=None, latency=None):
        self.top_score = top_score
        self.last_latency_ms = latency or {}
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int = 5):
        self.queries.append(query)
        return [make_chunk("c1"), make_chunk("c2")]


def stub_generation(pipeline, monkeypatch, text="A cited claim [1]."):
    """Replace the LLM call with a fixed, citation-valid answer."""
    class _Usage:
        prompt_tokens, completion_tokens = 10, 5

    class _Response:
        choices = [type("C", (), {"message": type("M", (), {"content": text})})]
        usage = _Usage()

    monkeypatch.setattr(pipeline.client.chat.completions, "create",
                        lambda **kwargs: _Response())


def test_answer_records_the_mode_it_ran(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "get_retriever", lambda mode: StubRetriever())
    stub_generation(pipeline, monkeypatch)

    assert pipeline.ask("q", mode="hybrid").retrieval_config == "hybrid"
    assert pipeline.ask("q", mode="vector").retrieval_config == "vector"


def test_mode_falls_back_to_the_environment(pipeline, monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")
    monkeypatch.setattr(pipeline, "get_retriever", lambda mode: StubRetriever())
    stub_generation(pipeline, monkeypatch)

    assert pipeline.ask("q").retrieval_config == "hybrid"


def test_requested_mode_reaches_the_retriever_factory(pipeline, monkeypatch):
    requested = []
    monkeypatch.setattr(pipeline, "get_retriever",
                        lambda mode: requested.append(mode) or StubRetriever())
    stub_generation(pipeline, monkeypatch)

    pipeline.ask("q", mode="hybrid_rerank")
    assert requested == ["hybrid_rerank"]


def test_rerank_top_score_is_carried_onto_the_answer(pipeline, monkeypatch):
    """Day 2 calibrates the abstention threshold on this number, so it has to
    make it out of the retriever and onto the Answer."""
    monkeypatch.setattr(pipeline, "get_retriever",
                        lambda mode: StubRetriever(top_score=7.25))
    stub_generation(pipeline, monkeypatch)

    assert pipeline.ask("q", mode="hybrid_rerank").retrieval_score == pytest.approx(7.25)


def test_non_reranking_modes_report_no_score(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "get_retriever", lambda mode: StubRetriever())
    stub_generation(pipeline, monkeypatch)

    assert pipeline.ask("q", mode="vector").retrieval_score is None


def test_rerank_latency_split_survives_into_the_answer(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "get_retriever", lambda mode: StubRetriever(
        top_score=1.0, latency={"retrieve": 120.0, "rerank": 340.0}))
    stub_generation(pipeline, monkeypatch)

    latency = pipeline.ask("q", mode="hybrid_rerank").latency_ms
    assert latency["retrieve"] == pytest.approx(120.0)
    assert latency["rerank"] == pytest.approx(340.0)
    assert "generate" in latency


def test_modes_without_a_latency_split_still_time_retrieval(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "get_retriever", lambda mode: StubRetriever())
    stub_generation(pipeline, monkeypatch)

    assert pipeline.ask("q", mode="vector").latency_ms["retrieve"] >= 0


def test_an_unknown_mode_fails_before_any_model_call(pipeline, monkeypatch):
    def fail(mode):
        raise AssertionError("retriever should never be built for a bad mode")

    monkeypatch.setattr(pipeline, "get_retriever", fail)
    with pytest.raises(ValueError, match="Unknown retrieval mode"):
        pipeline.ask("q", mode="hybrid_rerank_local")
