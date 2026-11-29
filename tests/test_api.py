"""Offline tests for the HTTP API the React app calls (api/server.py).

The pipeline is replaced with a stub, so no API key, vector store or model
download is needed.
"""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("langgraph")
pytest.importorskip("openai")

from fastapi.testclient import TestClient  # noqa: E402

from src.contracts import Answer, Chunk  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    import api.server as server

    def fake_ask(question, mode=None):
        if "unanswerable" in question:
            return Answer(text="I don't have enough information in the provided documents to answer this question.",
                          citations=[], contexts=[], abstained=True, prompt_version="v1",
                          retrieval_config=mode, latency_ms={"retrieve": 10.4}, usage={})
        chunk = Chunk(id="fda_71846.pdf::p7::c9", text="A major change\n  requires a  PAS.",
                      source="fda_71846.pdf", page=7, section="Unknown Section",
                      url="https://www.fda.gov/media/71846/download")
        return Answer(text="A major change requires a PAS. [1]", citations=[], contexts=[chunk],
                      abstained=False, prompt_version="v1", retrieval_config=mode,
                      latency_ms={"retrieve": 10.4, "generate": 900.6},
                      usage={"prompt_tokens": 100, "completion_tokens": 20}, retrieval_score=5.5)

    monkeypatch.setattr(server, "ask", fake_ask)
    monkeypatch.setitem(server.TITLES, "fda_71846.pdf", "Changes to an Approved NDA or ANDA")
    return TestClient(server.app)


def test_meta_reports_corpus_and_modes(client):
    body = client.get("/api/meta").json()
    assert body["corpus"]["documents"] > 0
    assert body["default_mode"] in [m["id"] for m in body["modes"]]


def test_answer_comes_back_with_titled_sources(client):
    body = client.post("/api/ask", json={"question": "major change?", "mode": "hybrid"}).json()
    assert body["abstained"] is False
    assert body["mode"] == "hybrid"
    src = body["sources"][0]
    assert src["n"] == 1
    assert src["title"] == "Changes to an Approved NDA or ANDA"
    assert src["section"] == ""                      # "Unknown Section" is hidden
    assert src["text"] == "A major change requires a PAS."  # PDF spacing tidied
    assert body["tokens"] == 120
    assert body["latency_ms"] == {"retrieve": 10, "generate": 901}


def test_refusal_has_no_sources(client):
    body = client.post("/api/ask", json={"question": "something unanswerable"}).json()
    assert body["abstained"] is True
    assert body["sources"] == []


def test_unknown_mode_is_a_400(client):
    res = client.post("/api/ask", json={"question": "q", "mode": "not-a-mode"})
    assert res.status_code == 400


def test_empty_question_is_rejected(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
