# FDA_GuidanceRAG — Progress

## Done — Day 0
- Environment: Python 3.11 venv, all packages installed, imports verified (noted LangChain v1 import path change for `EnsembleRetriever`)
- Repo: GitHub repo created, branch ruleset active on `main` (PR required to merge)
- API keys: OpenAI key in `.env`, billing set up with a $10 hard spend limit (Cohere key present, not yet used)
- Corpus: 84 FDA CMC guidance PDFs downloaded (CDER, Topic: Chemistry, Manufacturing, and Controls), validated — all have real, extractable text layers

## Done — Day 1, Hour 0
- `contracts.py`: shared `Chunk`, `Answer`, `Retriever` definitions

## Done — Day 1, Hours 1-4 (retrieval track)
- Parsing: `ingest/parse.py` → `data/parsed.jsonl` (1,571 pages, page numbers + section headings extracted)
- Chunking: `ingest/chunk.py` → `data/chunks.jsonl` (2,196 chunks, 600 tokens / 100-token overlap)
- Embedding: `ingest/embed.py` → all chunks embedded (`text-embedding-3-small`) and stored in ChromaDB (`data/chroma/`)
- Retrieval: `src/vector_retriever.py` — real `VectorRetriever` implementing the `Retriever` protocol, tested and working

## Done — Day 1, Hours 1-4 (generation track)
- Prompt: `prompts/answer_v1.yaml` — enforces per-sentence/bullet citations, explicit refusal phrase, includes a correct/incorrect citation example
- Pipeline: `src/pipeline.py` — LangGraph graph: retrieve → generate (`gpt-4o-mini`) → validate → retry (max 1) → abstain
- Citation validator: `src/citation_validator.py` — strict per-claim checking (sentences + bullets split separately), citation range validation
- UI: `app.py` — working Streamlit demo (question in, cited answer + expandable sources + timing/token metrics out)

**Sync 1 (end of Hour 4) is complete** — both tracks merged and working together end-to-end.

## Done — Day 1, Hours 5-8 (retrieval track / Person A)
- **BM25 (Hr 5):** `src/bm25_retriever.py` — BM25 Okapi over the same 2,196 chunks, ~0.7s to build the index at startup. Tokenizer keeps dotted section/regulation numbers intact (`211.100`, `3.2.P.5`) so exact CFR lookups can match. Verified on the ICH Q7 case: for the bare query `ICH Q7`, all five top BM25 hits literally contain "Q7" (rank 1 is the real cross-reference, *"ICH guidance for industry Q7 Good Manufacturing Practice"*) — exactly what vector search was missing.
- **Hybrid fusion (Hr 6):** `src/hybrid_retriever.py` — weighted reciprocal rank fusion (RRF_K=60) over a 50-candidate pool from each retriever, weights 0.6 vector / 0.4 BM25. Written against our own `Retriever` protocol rather than LangChain's `EnsembleRetriever`: same weighted-RRF algorithm, but no `Document` ↔ `Chunk` round trip, and no exposure to the v1 import-path churn already noted on Day 0.
- **Reranking (Hr 7):** `src/rerank_retriever.py` — `cross-encoder/ms-marco-MiniLM-L-6-v2` reranks 50 candidates down to 5, keeping `top_score` as the abstention signal for Day 2 calibration. Model loads lazily, times retrieval and reranking separately so the ablation can price the rerank stage. `src/cohere_rerank_retriever.py` wires Cohere Rerank behind the identical interface for comparison (needs `COHERE_API_KEY`; note the two `top_score` scales are *not* comparable — Cohere returns 0-1 relevance, the cross-encoder an unbounded logit, so thresholds calibrate per reranker).
- **`RETRIEVAL_MODE` flag (Hr 8 — the one that matters):** `src/config.py` — `vector` / `hybrid` / `hybrid_rerank` / `hybrid_rerank_cohere`, resolved as explicit argument > env var > default, with a cached factory so each stack is built once per process. Threaded end to end: `ask(query, mode=...)`, `Answer.retrieval_config` records the stack that actually ran, `Answer.retrieval_score` carries `top_score`, and `latency_ms` now splits `retrieve` from `rerank`. Streamlit has a mode switcher in the sidebar. **The ablation table is now just a loop over `RETRIEVAL_MODES`.**
- **Tests:** `tests/` — 30 tests, all offline (no API key, no Chroma, no model download): BM25 on a hand-built corpus, fusion and reranking driven by stub retrievers / stub cross-encoder / stub Cohere client, and pipeline tests asserting the mode, score, and latency split survive the trip through the graph.
- **Tooling:** `scripts/compare_modes.py` — runs one query through every mode and prints top-k plus top-k overlap against the `vector` baseline. Qualitative counterpart to Day 2's quantitative ablation.
- **Handoff:** `docs/retrieval-handoff.md` — what the eval track calls, the ablation loop, abstention-calibration guidance, the retrieval cases the golden set should cover, and the known gaps.
- **Shipped on** `claude/dreamy-pasteur-qkgfjn` (14 files, +968/−25). Not yet merged to `main` — needs a PR.

### Open items for the retrieval track
- The default mode is `hybrid_rerank`, chosen on expectation, **not** on evidence. Day 2's ablation is what should set it.
- Fusion weights (0.6/0.4) are the plan's starting values and unswept. Worth a sweep on Day 2 if time allows.
- The cross-encoder was never run against the live model here (HuggingFace is blocked by this environment's egress policy, so the checkpoint could not be downloaded); the rerank logic is covered by stub-based tests and the `sentence_transformers.CrossEncoder.predict` signature was verified against the installed package. Same for the Cohere path, which has never made a live API call. **First local run of each still needs eyes on it.**

## Done — Documentation
- `README.md` — public-facing project overview, architecture diagram (Mermaid), status table, tech stack
- `docs/demo-script.md` — shot-by-shot script for a 2-minute demo video (not yet recorded)

## Known findings from testing
- **"Q7" collides with FAQ question numbering (new, Hour 5).** Several FDA Q&A-format guidances number their questions `Q1:`, `Q2:`, … `Q7:`. Asking the full natural question *"What does ICH Q7 require for equipment cleaning?"* gets BM25 rank 1 = `fda_87051.pdf` p10, whose only "Q7" is the seventh FAQ item in an unrelated document — and none of the top 5 are the real ICH Q7 cross-reference, even though the bare `ICH Q7` query nails all five. The longer question's other terms dilute the rare-token signal, and the surviving match is a false friend. This is a concrete argument for both halves of the stack: fusion keeps the vector retriever's topical hits in play, and the cross-encoder gets a shot at demoting an FAQ header that shares a token but not a meaning. **Worth keeping as an eval question — it is exactly the kind of case an ablation table should show reranking earning its keep on.**
- **Corpus does not include ICH Q7 itself** (only 41 chunk-level mentions/citations of it within other guidances). Pure vector search misses exact-term matches like "ICH Q7" in favor of semantically similar content. Verified this is a genuine retrieval limitation, not a bug — confirmed the retriever works correctly on in-corpus topics (e.g., container closure systems). This was the primary motivator for the hybrid (BM25 + vector) retrieval built in Hours 5-8.
- **Citation coverage gap (found and fixed):** initial prompt + loose validator allowed answers with only one citation at the end of a multi-sentence, multi-bullet response. Fixed with a stronger prompt (explicit example of correct vs. incorrect citation style) and a stricter validator that checks bullets and sentences separately.
- Some Table-of-Contents pages produce a section heading with dot-leader/page-number artifacts — cosmetic only, doesn't affect content pages or answer quality.

## Next up — Day 1, Hours 5-8 (generation track / Person B)
- Golden evaluation set (80 questions: single-chunk, multi-chunk, keyword/section, unanswerable, ambiguous)
- Retrieval-side requests for the golden set are in `docs/retrieval-handoff.md` §4 — exact-term lookups, the Q7/FAQ-numbering trap, multi-chunk synthesis, and in-domain unanswerables are the cases where the four modes visibly diverge

## Blocking for Day 2
- **`claude/dreamy-pasteur-qkgfjn` needs a PR into `main`** before the eval runner can import `src.config`
- **Someone must run `python -m scripts.compare_modes` once locally** — the cross-encoder and Cohere paths have never touched their live models (see Open items above). Better to find a model-loading failure now than inside a 320-call sweep

## Then — Day 2
- Eval runner + response cache
- Deterministic metrics (recall@5, MRR, citation validity, abstention recall/precision)
- Ragas LLM-judged metrics (faithfulness, answer relevancy, context precision)
- Full ablation run across all 4 retrieval configs (`RETRIEVAL_MODES`)
- Abstention threshold calibration
- GitHub Actions CI gate with hard/soft thresholds, demonstrated failing on a deliberately broken PR
- Failure analysis on worst-scoring questions
- Final README additions (ablation table, methodology, failure analysis, cost/latency) + recorded demo video
