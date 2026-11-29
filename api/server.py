"""HTTP API for the React front end (web/).

Wraps the same `ask()` pipeline the Streamlit app and the evaluation use, so
the answers are identical; this file only reshapes them into JSON.

    uvicorn api.server:app --reload --port 8000

Endpoints
    GET  /api/meta   corpus size, evaluation headline numbers, search modes
    POST /api/ask    {"question": "...", "mode": "hybrid_rerank"} -> answer + sources

If web/dist exists (after `npm run build` in web/), the built front end is
served from / as well, so one command runs the whole app.
"""
import json
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import RETRIEVAL_MODES, resolve_mode
from src.pipeline import ask

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WEB_DIST = ROOT / "web" / "dist"

# Plain-English names for the search modes, in the order the UI shows them.
MODE_INFO = [
    {"id": "hybrid_rerank", "label": "Best balance", "note": "Hybrid search + local reranker (default)"},
    {"id": "hybrid_rerank_cohere", "label": "Most accurate", "note": "Hybrid search + Cohere reranker (needs a Cohere key)"},
    {"id": "hybrid", "label": "Faster", "note": "Meaning + keyword search, no reranker"},
    {"id": "vector", "label": "Basic", "note": "Meaning search only"},
]

# Headline results for the default mode, copied from README "Results"
# (eval/results/retrieval_summary.md and generation_summary.md).
EVAL_HEADLINE = {
    "questions": 86,
    "recall_at_5": 0.92,
    "faithfulness": 0.98,
    "unanswerable_refused": "12/12",
}


def _load_corpus_stats() -> dict:
    sources, pages = set(), 0
    with (DATA / "parsed.jsonl").open(encoding="utf-8") as f:
        for line in f:
            pages += 1
            sources.add(json.loads(line)["source"])
    return {"documents": len(sources), "pages": pages}


def _load_titles() -> dict[str, str]:
    path = DATA / "doc_titles.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


CORPUS = _load_corpus_stats()
TITLES = _load_titles()

app = FastAPI(title="FDA GuidanceRAG API")
# The Vite dev server (npm run dev) runs on port 5173.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    mode: str | None = None


def _tidy(text: str) -> str:
    """Collapse the line breaks and spacing left over from PDF extraction."""
    return re.sub(r"\s+", " ", text).strip()


@app.get("/api/meta")
def meta() -> dict:
    return {
        "corpus": CORPUS,
        "eval": EVAL_HEADLINE,
        "modes": [m for m in MODE_INFO if m["id"] in RETRIEVAL_MODES],
        "default_mode": resolve_mode(),
    }


@app.post("/api/ask")
def ask_question(req: AskRequest) -> dict:
    # A plain `def` endpoint: FastAPI runs it in a worker thread, so the slow
    # pipeline call doesn't block other requests.
    try:
        mode = resolve_mode(req.mode)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err

    try:
        answer = ask(req.question.strip(), mode=mode)
    except Exception as err:  # e.g. a missing API key for the chosen mode
        raise HTTPException(status_code=502, detail=f"The pipeline failed: {err}") from err

    sources = [] if answer.abstained else [
        {
            "n": i,
            "title": TITLES.get(c.source, c.source),
            "file": c.source,
            "page": c.page,
            "section": "" if c.section == "Unknown Section" else c.section,
            "url": c.url,
            "text": _tidy(c.text),
        }
        for i, c in enumerate(answer.contexts, 1)
    ]
    usage = answer.usage or {}
    return {
        "question": req.question.strip(),
        "answer": answer.text,
        "abstained": answer.abstained,
        "sources": sources,
        "mode": answer.retrieval_config,
        "latency_ms": {k: round(v) for k, v in (answer.latency_ms or {}).items()},
        "tokens": usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0),
        "top_score": answer.retrieval_score,
    }


# Serve the built React app (web/dist) when it exists. Mounted last so the
# /api routes above take priority.
if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
