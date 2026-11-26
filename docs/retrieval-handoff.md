# Retrieval layer — handoff

**From:** retrieval track (Person A), Day 1 Hours 5–8
**To:** evaluation track (Person B), Day 1 Hours 5–8 → Day 2
**Branch:** `claude/dreamy-pasteur-qkgfjn` — not yet merged to `main`
**Status:** four retrieval stacks built and switchable; 30 offline tests pass; two paths not yet run against their live models (see [Known gaps](#known-gaps))

The short version: **the ablation table is now a loop over `RETRIEVAL_MODES`.** Everything below is detail about how to write that loop and what not to trip over.

---

## 1. What you can call

One function, one flag. You should not need to import any retriever directly.

```python
from src.config import RETRIEVAL_MODES   # ("vector", "hybrid", "hybrid_rerank", "hybrid_rerank_cohere")
from src.pipeline import ask

answer = ask("What must be documented for equipment cleaning?", mode="hybrid_rerank")
```

`ask()` returns an `Answer` (`src/contracts.py`). Three fields matter for evaluation, and two of them are new:

| Field | Type | Notes |
|---|---|---|
| `text` | `str` | The generated answer, or the refusal phrase |
| `contexts` | `list[Chunk]` | **The retrieved top 5 — this is what recall@5 and MRR score against.** Compare `chunk.id` to your `expected_chunk_ids` |
| `abstained` | `bool` | True when the system refused |
| `retrieval_config` | `str` | **New.** The mode that actually ran. Every row of the ablation table should be keyed on this rather than on what you *think* you asked for |
| `retrieval_score` | `float \| None` | **New.** The reranker's score for the best chunk. `None` in `vector` and `hybrid` modes. This is the abstention-calibration signal |
| `latency_ms` | `dict` | **Changed.** Now splits `retrieve` / `rerank` / `generate`. Reranking modes report all three; the others have no `rerank` key — use `.get("rerank", 0)` |
| `usage` | `dict` | `prompt_tokens`, `completion_tokens` |

`Chunk.id` format is unchanged: `f"{source}::p{page}::c{idx}"`, e.g. `fda_106935.pdf::p11::c3`.

### The ablation loop

```python
rows = []
for mode in RETRIEVAL_MODES:
    for q in golden_set:
        a = ask(q["q"], mode=mode)
        rows.append({
            "mode": a.retrieval_config,        # not `mode` — record what ran
            "qid": q["id"],
            "retrieved": [c.id for c in a.contexts],
            "hit": bool(set(q["expected_chunk_ids"]) & {c.id for c in a.contexts}),
            "abstained": a.abstained,
            "score": a.retrieval_score,
            "latency_ms": a.latency_ms,
            "usage": a.usage,
        })
```

**Cache on `(mode, question, prompt_version)`,** not on the question alone. The same question in two modes is two different runs and must not share a cache entry.

### Retrieval-only evaluation

Recall@5 and MRR don't need generation. Skipping it saves the entire generation cost of the sweep:

```python
from src.config import get_retriever

chunks = get_retriever("hybrid").retrieve(question, k=5)
```

`get_retriever` is `lru_cache`d, so call it freely — the Chroma connection, BM25 index, and cross-encoder are each built once per process. For the reranking stacks, read `retriever.top_score` right after the call.

---

## 2. The four modes

| Mode | Stack | Needs |
|---|---|---|
| `vector` | Chroma + `text-embedding-3-small` | `OPENAI_API_KEY` |
| `hybrid` | Vector + BM25, weighted RRF (0.6 / 0.4), 50-candidate pool | `OPENAI_API_KEY`, `data/chunks.jsonl` |
| `hybrid_rerank` | Hybrid → `cross-encoder/ms-marco-MiniLM-L-6-v2` → top 5 | above + ~90 MB model download on first use |
| `hybrid_rerank_cohere` | Hybrid → Cohere Rerank API → top 5 | above + `COHERE_API_KEY` |

Precedence: explicit `mode=` argument > `RETRIEVAL_MODE` env var > default in `src/config.py`. An unknown mode raises `ValueError` listing the valid ones, and it raises *before* any model call — a typo in your sweep fails fast and cheap rather than burning tokens.

The knobs live at the top of `src/config.py`: `DEFAULT_MODE`, `HYBRID_WEIGHTS`, `FETCH_K`, `CANDIDATE_K`.

---

## 3. Calibrating abstention on `retrieval_score`

This is the Day 2 task the `top_score` plumbing exists for.

The signal is the reranker's score for the single best chunk out of the 50 candidates. The intuition: when nothing in the corpus is relevant, even the best of 50 candidates scores poorly. Collect the score for every golden question, split by `answerable`, and pick the threshold that best separates them.

**Three things to be careful about:**

1. **The scales are not comparable across rerankers.** The local cross-encoder returns an unbounded logit — negative values are normal and not a bug. Cohere returns a 0–1 relevance probability. A threshold calibrated on one is meaningless on the other, so calibrate per reranker and store which one each threshold belongs to. (We haven't measured the cross-encoder's actual range on this corpus — see [Known gaps](#5-known-gaps) — so treat the first sweep's score distribution as the thing that tells you where the threshold can even live.)

2. **`vector` and `hybrid` have no score at all** (`retrieval_score is None`). Score-based abstention is only available in reranking modes. If the ablation shows `hybrid` winning on retrieval quality, that's a genuine trade-off to write up: you'd be giving up the abstention signal to get it.

3. **Calibrate on the golden set, report on the golden set, and say so.** With 12 unanswerable questions out of 80 the threshold will be noisy; a leave-one-out or simple train/test split is worth the extra loop, and either way the write-up should be explicit that the threshold was fit on the same data it's reported on.

Useful framing for the write-up: the threshold is a precision/recall dial on abstention. Set it high and the system refuses good questions; set it low and it answers ones it shouldn't. The ROC-style curve across candidate thresholds is a strong README artifact.

---

## 4. Golden-set questions this layer specifically wants

From testing the retrievers, these are the cases where the modes visibly diverge — worth making sure the golden set covers them:

- **Exact-term lookups.** `ICH Q7`, CFR cites like `21 CFR 211.100`, section numbers like `3.2.P.5`. The BM25 tokenizer deliberately keeps dotted numbers intact so these can match exactly. This is where `hybrid` should beat `vector` outright — the headline result for the write-up.
- **The Q7 / FAQ-numbering trap.** Several FDA Q&A guidances number their questions `Q1:`, `Q2:`, … `Q7:`. Asking *"What does ICH Q7 require for equipment cleaning?"* gets BM25 rank 1 = `fda_87051.pdf` p10, whose only "Q7" is the seventh FAQ item in an unrelated document. None of BM25's top 5 are the real ICH Q7 cross-reference — even though the bare query `ICH Q7` nails all five. A lexical false friend that reranking should catch and pure BM25 cannot. **Please include this exact question.**
- **Multi-chunk synthesis.** Reranking earns its keep by pulling the second and third genuinely relevant chunks above near-duplicates of the first.
- **Unanswerable but in-domain.** These drive the abstention calibration in §3. Plausible-sounding, genuinely absent — the further from the corpus they look, the less the threshold learns.

Corpus caveat worth remembering: **ICH Q7 itself is not in the corpus.** There are 41 chunk-level references to it inside other guidances, but not the document. Any expected answer about ICH Q7's *contents* is unanswerable; questions about what other guidances *say about* it are answerable.

---

## 5. Known gaps

Be aware of these before you build on top:

- **The cross-encoder has never run against the live model here.** HuggingFace was blocked by the build environment's egress policy, so the checkpoint never downloaded. The rerank logic is covered by stub-based tests and the `CrossEncoder.predict` signature was verified against the installed `sentence-transformers` 6.1.0 — but nobody has watched it score a real query. **Run `python -m scripts.compare_modes` once before trusting a sweep**; budget for the first-run download.
- **The Cohere path has never made a live API call.** Same caveat, plus the response-shape assumption (`response.results[i].index` / `.relevance_score`). If it breaks, it breaks in `src/cohere_rerank_retriever.py:retrieve` and nowhere else. It's the optional fourth mode — drop it from the sweep if it costs you time.
- **The default mode and the fusion weights are guesses.** `hybrid_rerank` and 0.6 / 0.4 were chosen on expectation. Your table should set them; a weight sweep is worth an hour if Day 2 has one spare.
- **Reranking latency is unmeasured.** It's 50 cross-encoder pairs per query on CPU. The `latency_ms["rerank"]` split exists precisely so the ablation can price it — if it turns out to cost more than it wins, that's a finding, not a failure.
- **`get_retriever` is cached per process.** If you mutate `HYBRID_WEIGHTS` between sweeps in one process, call `get_retriever.cache_clear()` or the old retriever comes back.

---

## 6. What I need from you

- **The golden set's schema, as actually written.** I've assumed `{"id", "q", "expected_chunk_ids", "answerable", "type"}` per the plan. If the field names drifted, say so and I'll match.
- **Whether `expected_chunk_ids` are real chunk ids from `data/chunks.jsonl`.** Recall@5 compares them verbatim against `Chunk.id`; a hand-written id that doesn't exist scores as a miss forever and looks like a retrieval bug.
- **A heads-up before the sweep runs**, so I can watch the first reranking run rather than discovering a model-loading failure inside a 320-call loop.

---

## 7. Reference

```bash
python -m pytest tests/ -q                    # 30 offline tests, no key needed
python -m src.config                          # print resolved mode
python -m src.bm25_retriever                  # BM25 demo (no OpenAI key needed)
python -m scripts.compare_modes "your query"  # all four modes side by side
RETRIEVAL_MODE=hybrid streamlit run app.py    # UI in a given mode
```

| File | What's in it |
|---|---|
| `src/config.py` | The flag, the factory, all tunable constants |
| `src/contracts.py` | `Chunk`, `Answer`, `Retriever`, `RetrievalMode` |
| `src/bm25_retriever.py` | BM25 Okapi + the tokenizer that preserves dotted numbers |
| `src/hybrid_retriever.py` | Weighted RRF fusion |
| `src/rerank_retriever.py` | Local cross-encoder, `top_score` |
| `src/cohere_rerank_retriever.py` | Hosted reranker, same interface |
| `tests/test_retrieval.py` | Stack behavior |
| `tests/test_pipeline_modes.py` | That the flag survives the pipeline |
