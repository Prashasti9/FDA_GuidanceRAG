<div align="center">

# 📋 FDA GuidanceRAG

### Ask FDA regulatory guidance documents a question. Get a cited answer — or an honest "I don't know."

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-black?style=for-the-badge)](https://www.langchain.com/langgraph)
[![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com/)
[![Chroma](https://img.shields.io/badge/ChromaDB-FF6F00?style=for-the-badge)](https://www.trychroma.com/)
[![Ragas](https://img.shields.io/badge/Ragas-eval-6A5ACD?style=for-the-badge)](https://docs.ragas.io/)
[![RAG quality gate](https://github.com/Prashasti9/FDA_GuidanceRAG/actions/workflows/eval.yml/badge.svg)](https://github.com/Prashasti9/FDA_GuidanceRAG/actions/workflows/eval.yml)

**Recall@5 92%** · **Faithfulness 0.98** · **12/12 unanswerable questions refused** · **CI blocks regressions**

**[▶ Try the live demo](https://prashasti9.github.io/FDA_GuidanceRAG/)** · saved answers from the real system; run it locally to ask anything

</div>

---

## 🧠 What is this, in plain English?

Imagine handing an assistant a filing cabinet full of dense FDA regulatory documents — hundreds of pages about drug manufacturing, quality control, and CFR rules — and then just **asking it questions out loud**.

> *"What type of supplement is generally required for major manufacturing changes in drug products?"*

Instead of reading 80 pages yourself, **FDA GuidanceRAG** finds the right passages, answers you directly, and footnotes every sentence with the document and page it came from. If the documents don't contain the answer, it says so instead of guessing.

That's a **RAG system** (Retrieval-Augmented Generation). The interesting part of this project isn't the chatbot — it's the **measurement**: an 86-question exam, a comparison of four search strategies, and an automatic check that blocks any code change that makes the system worse.

---

## 👀 See it in action

<p align="center">
  <a href="https://prashasti9.github.io/FDA_GuidanceRAG/"><img src="docs/demo.gif" alt="A short recording of the web app: asking about supplements for major manufacturing changes, getting an answer with a citation after each sentence, opening citation 1 to read the source passage, then asking about ICH Q7 and getting a 'Not in the documents' refusal" width="860"/></a>
</p>
<p align="center"><b>A 15-second tour.</b> Ask a question, get an answer with a citation on every sentence, click a citation to read the exact passage, and watch it refuse a question the documents can't answer.</p>

<table>
<tr>
<td width="50%"><img src="docs/app-refusal.png" alt="The web app refusing a question about ICH Q7 with a 'Not in the documents' card"/></td>
<td width="50%"><img src="docs/app-source-panel.png" alt="A side panel showing the full passage behind citation 2, with a link to open the document on fda.gov"/></td>
</tr>
<tr>
<td align="center"><b>An honest refusal</b><br/>ICH Q7 is cited 41 times in the corpus, but the document itself isn't in it, so the system says it doesn't know.</td>
<td align="center"><b>Check any citation</b><br/>Click a citation to read the exact passage the answer came from, with a link to the document on fda.gov.</td>
</tr>
</table>

Run it yourself: see [Quick start](#-quick-start).

---

## ⚙️ What is this, technically?

A domain-specific "Ask My Docs" system over 84 FDA CMC (Chemistry, Manufacturing, and Controls) guidance documents:

- **Four switchable retrieval stacks** — dense vector search, BM25 + vector hybrid (weighted reciprocal rank fusion), and two cross-encoder rerankers (local MiniLM and Cohere Rerank). One flag, `RETRIEVAL_MODE`, selects the stack, so every configuration can be measured side by side
- **Citation-enforced generation** — every sentence must cite a retrieved chunk, checked by a strict validator, not just requested in the prompt
- **Retry, then refuse** — a LangGraph state machine retries once if citations fail validation, then refuses rather than return an unverified answer
- **A golden evaluation set** — 86 questions, including 12 the corpus genuinely cannot answer
- **A CI quality gate** — GitHub Actions runs a fixed exam on every pull request and blocks the merge if quality drops

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[📄 84 FDA CMC<br/>Guidance PDFs] --> B[🔧 Parse<br/>text + page + section]
    B --> C[✂️ Chunk<br/>600 tokens, 100 overlap]
    C --> D[🧬 Embed<br/>text-embedding-3-small]
    D --> E[(🗄️ ChromaDB)]
    C --> L[🔤 BM25 index]

    F[❓ Question] --> G[🔍 Retrieve<br/>50 candidates]
    E --> G
    L --> G
    G --> M[⚖️ Fuse<br/>weighted RRF 0.6/0.4]
    M --> N[🎯 Rerank<br/>cross-encoder → top 5]
    N --> H[🤖 Generate<br/>gpt-4o-mini + citation prompt]
    H --> I{✅ Citations<br/>valid?}
    I -- No, retry once --> H
    I -- Yes --> J[📎 Cited answer]
    I -- Still invalid --> K[🚫 Refuse]

    style A fill:#4285F4,color:#fff
    style E fill:#FF6F00,color:#fff
    style L fill:#FF6F00,color:#fff
    style N fill:#9C27B0,color:#fff
    style J fill:#34A853,color:#fff
    style K fill:#EA4335,color:#fff
```

The model can also refuse on its own when the retrieved text doesn't contain the answer — that's how all 12 unanswerable questions were handled.

---

## 📊 Results

All numbers come from the files in [`eval/results/`](eval/results/) and can be reproduced with the commands in [Reproducing the evaluation](#-reproducing-the-evaluation).

### Part A — Can it find the right page?

Retrieval only, on the 66 answerable golden questions. *Recall@5* = the right chunk is in the top 5. *MRR@5* = how high it ranks (1.0 = always first).

| Mode | Recall@5 | MRR@5 | CFR-citation questions | Median latency | p95 latency |
|---|---|---|---|---|---|
| `vector` | 85% | 0.61 | 75% | 226 ms | 464 ms |
| `hybrid` | 88% | 0.62 | 75% | 248 ms | 366 ms |
| `hybrid_rerank` (local) | 92% | 0.73 | 83% | 564 ms | 745 ms |
| `hybrid_rerank_cohere` | **98%** | **0.87** | **100%** | 966 ms | 1,928 ms |

With 66 questions, each recall figure carries roughly ±10 points of uncertainty — small gaps are ties.

### Part B — Does it write good, honest answers?

Full pipeline. Faithfulness and answer relevancy are scored by Ragas with `gpt-4o-mini` as the judge (temperature 0).

| Mode | Answered real questions | Refused unanswerable | Citations valid | Cited the expected page | Faithfulness | Answer relevancy | Median time |
|---|---|---|---|---|---|---|---|
| `vector` | 92% (61/66) | **12/12** | 100% | 82% | 0.98 | 0.88 | 2.0 s |
| `hybrid_rerank` | **100%** (66/66) | **12/12** | 100% | 85% | 0.98 | 0.89 | 2.3 s |
| `hybrid_rerank_cohere` | 98% (65/66) | **12/12** | 100% | **91%** | 0.97 | 0.89 | 3.0 s |

Generation cost about **$0.04 per mode** for all 86 questions (estimated from token counts at `gpt-4o-mini` list prices).

---

## 🔎 What we learned

**1. Reranking is the biggest single win.** The local cross-encoder lifts recall from 85% to 92% and MRR from 0.61 to 0.73, for about 350 ms. On a stability-testing query, both rerankers surfaced *"ANDAs: Stability Testing of Drug Substances"* — the guidance actually about the topic — which neither vector nor hybrid search returned at all.

**2. Cohere is the most accurate reranker, but not free.** 98% recall and 0.87 MRR versus 92% and 0.73 locally. But it is ~1.7× slower, costs money per call, its trial key is limited to 10 calls a minute, and it sends document text to a third party — which matters for regulated pharma content. The two rerankers disagreed on only 6 questions (Cohere right on 5, local on 1); that gap is suggestive but not statistically conclusive at this sample size (exact McNemar p ≈ 0.22).

**3. Hybrid search did *not* help where we expected.** Both `vector` and `hybrid` scored 75% (9/12) on CFR-citation questions. Likely reasons: the most-cited regulation, 21 CFR 314.70, appears in 95 chunks, so exact matching can't single out the right one; most questions were LLM-drafted from their own chunk, so they share vocabulary with it, which helps vector search; and 12 questions is too few to call it either way. We report it rather than tune until it looks good.

**4. Retrieval decides *coverage*; the prompt and validator decide *honesty*.** Faithfulness is ~0.98 in every mode. What better retrieval changes is whether the system answers at all: wrongful refusals dropped from 5 (`vector`) to 0 (`hybrid_rerank`). Four of vector's five refusals were exactly the questions where it failed to retrieve the right page — **the system failed safely rather than hallucinating.**

**5. A trap only reranking catches.** ICH Q7 is cited 41 times in the corpus, but the document itself isn't in it. For *"What does ICH Q7 require for equipment cleaning?"*, BM25 ranks a page whose only "Q7" is the seventh item of an unrelated FAQ. All modes correctly refused this question.

**6. Stronger retrieval makes the system more willing to answer vague questions.** Refusals on deliberately vague questions like *"When is it due?"* fell from 6/8 (`vector`) to 3/8 (Cohere). Good retrieval always finds *something* plausible. The right response to these is a clarifying question, which the system doesn't yet do.

**7. The LLM judge is useful but noisy.** Spot-checking the three lowest faithfulness scores: two were judge errors on answers copied nearly verbatim from the source, and one was a real failure. We treat Ragas as a signal, paired with deterministic checks.

**8. "Valid citation" ≠ "true citation."** The validator checks that every sentence has an in-range `[n]` marker. In the one real faithfulness failure, the marker pointed to a page that didn't support the sentence — and passed. Checking that the cited chunk actually entails the claim is the obvious next step.

**9. Measure what production sees.** The first latency measurement for the local reranker was 11 s; 10 s of that was loading the model. Measured warm, in one process, it's ~0.57 s.

---

## 🛡️ CI quality gate

Every pull request runs [`eval/gate.py`](eval/gate.py) on GitHub Actions. It's a required status check, so **a pull request that fails it cannot be merged.**

| Check | What it measures | Threshold |
|---|---|---|
| `recall_at_5` | right chunk in top 5, all 66 answerable questions | ≥ 0.85 |
| `mrr_at_5` | rank of the right chunk | ≥ 0.65 |
| `correct_refusals` | all 12 unanswerable questions refused | = 1.00 |
| `answered` | fixed sample of 20 answerable questions answered | ≥ 0.90 |
| `citations_valid` | answers passing the citation validator | ≥ 0.95 |
| `faithfulness` | Ragas faithfulness on those answers | ≥ 0.85 |

Thresholds sit just below the measured baseline, so normal run-to-run noise passes and real regressions fail. Faithfulness gets a wider margin: the LLM judge isn't fully repeatable, and identical code scored 0.97, 0.98 and 0.89 on different runs. At 0.90 the gate once failed unchanged code, so the bar is 0.85, still above the deliberately broken reranker's 0.83. The report names any answer scoring below 0.7, so a failure points at the answer to inspect. Cohere is excluded from CI because of its rate limit. A run takes about 10 minutes and costs a few cents in API calls; per-stage timings in the log show about 80% of that is the cross-encoder reranking on GitHub's CPU-only runner.

### Proving it works: a deliberate bug

We opened a pull request that changed **one character** — flipping the reranker's sort so it returned the 5 *worst* pages instead of the 5 best.

| Check | Normal | With the bug |
|---|---|---|
| Recall@5 | 0.92 | **0.02** ❌ |
| MRR@5 | 0.73 | **0.02** ❌ |
| Answered | 1.00 | **0.15** ❌ |
| Faithfulness | 0.98 | **0.83** ❌ |
| Refused unanswerable | 1.00 | 1.00 ✅ |
| Citations valid | 1.00 | 1.00 ✅ |

The gate failed on four independent checks and blocked the merge. Even with useless context, the system **degraded safely**: it refused 85% of questions rather than invent answers.

<p align="center">
  <img src="docs/ci-gate-fail-summary.png" alt="CI gate report showing recall_at_5 0.02 FAIL" width="800"/>
</p>
<p align="center">
  <img src="docs/ci-gate-blocked-pr.png" alt="Pull request with the required eval-gate check failing and merge blocked" width="800"/>
</p>

**The first red build wasn't the failure we planted.** With bad context, the Ragas judge's output hit its token limit and crashed the gate before it could print a report — a crash that could equally have blocked a perfectly good pull request. We fixed the harness: the judge got a larger output limit, an unscorable answer is skipped and reported instead of crashing everything, too many judge errors fail closed, and the report always prints.

---

## 🧪 The golden evaluation set

86 questions in [`eval/golden.jsonl`](eval/golden.jsonl):

| Type | Count | Purpose |
|---|---|---|
| Single-chunk factual | 44 | baseline retrieval and answering |
| CFR-citation lookup | 12 | where keyword search should help |
| Multi-page | 10 | answers that need two chunks |
| Unanswerable | 12 | topics confirmed to appear **0 times** in the corpus (e.g. EU GMP Annex 1, mRNA vaccines, semaglutide) |
| Deliberately vague | 8 | *"When is it due?"* — no single right answer |

**How it was built, honestly:**

- **60 questions were drafted by `gpt-4o-mini`** from chunks sampled across documents (at most 2 per document), after filtering out cover pages, tables of contents, and boilerplate (2,196 → 1,889 usable chunks).
- **Each draft was reviewed by an LLM against the full chunk text**, with a human checking the flagged cases: 31 kept, 16 fixed, 10 dropped (bibliographies, boilerplate, or answers that lived on a different page).
- **36 questions were written by hand**, including all unanswerable, multi-page, and vague ones.
- **No chunk ID was typed by hand.** Expected IDs were found by searching for exact sentences, and the build step rejects any ID that doesn't exist. Where overlapping chunks both contain the answer, both count as correct.

---

## ⚠️ Limitations

- **Small sample.** 66 answerable questions means about ±10 points of uncertainty on recall.
- **Easier than real users.** Most questions were drafted from the chunk they test, so they share its wording.
- **Thresholds and conclusions come from the same data.** There's no held-out test set.
- **A small, cheap judge.** `gpt-4o-mini` grades faithfulness and makes mistakes (see finding 7).
- **"Found both pages" isn't scored yet.** For multi-page questions, finding *either* page counts as a hit, which is why that column is 100% everywhere.
- **Untuned settings.** The 0.6/0.4 fusion weights and chunk size were set on expectation, not swept.
- **No score-based refusal.** The reranker score separates answerable from unanswerable questions well (median +5.9 vs +0.02), but refusals are still decided by the model; we haven't needed a threshold yet.
- **No clarifying questions** for vague input (see finding 6).
- **Broad questions can be refused.** For *"What documentation is required for CMC postapproval changes?"*, search returns cover pages and introductions (they contain all the right keywords but no answer), so the model correctly says it doesn't know. Specific questions work; filtering front-matter pages is the fix.

---

## 🚀 Quick start

```bash
git clone https://github.com/Prashasti9/FDA_GuidanceRAG.git
cd FDA_GuidanceRAG
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# API keys go in .env (never commit this file)
echo "OPENAI_API_KEY=your_key_here" > .env
# optional, only for the hybrid_rerank_cohere mode:
# echo "COHERE_API_KEY=your_key_here" >> .env

# Offline tests — no API key needed
python -m pytest tests/ -q
```

**Run the web app** (React front end + Python API, two terminal tabs; needs [Node.js](https://nodejs.org/) 20.19+):

```bash
# Tab 1: the API (from the repo root, venv active)
uvicorn api.server:app --port 8000

# Tab 2: the front end
cd web
npm install        # first time only
npm run dev        # open http://localhost:5173
```

A lighter Streamlit version is also included: `streamlit run app.py`.

**Online demo.** GitHub Pages can only serve static files, so the online demo is a build of the same React app that reads saved answers instead of calling the Python API. The answers in [`web/public/demo/`](web/public/demo/) are real output from the pipeline, produced by `python -m scripts.build_demo_data`; [`.github/workflows/pages.yml`](.github/workflows/pages.yml) publishes the demo build (`npm run build:demo`). **[Try it here](https://prashasti9.github.io/FDA_GuidanceRAG/)**, or run it locally to ask anything.

The parsed text, chunks, and vector store are already in [`data/`](data/). To rebuild them from the PDFs: `python -m ingest.parse`, then `python -m ingest.chunk`, then `python -m ingest.embed`.

The first `hybrid_rerank` run downloads the cross-encoder (~90 MB) and caches it.

---

## 🔁 Reproducing the evaluation

| What | Command | Time | Cost |
|---|---|---|---|
| Retrieval ablation (Part A) | `python -m eval.run_retrieval` | ~3 min (+10 for Cohere) | < $0.01 |
| Generate answers (Part B) | `python -m eval.run_generation run` | ~20 min | ~$0.15 |
| Grade answers with Ragas | `python -m eval.run_generation judge` | ~5 min | < $0.50 |
| CI gate, locally | `python -m eval.gate` | ~3 min | a few cents |
| Warm latency per mode | `python -m scripts.measure_latency` | ~1 min | < $0.01 |
| Compare modes on one query | `python -m scripts.compare_modes "your question"` | seconds | < $0.01 |
| Rebuild the golden set | `python -m eval.build_golden draft` → review CSV → `compile` | — | ~$0.02 |

Every run saves after each question and resumes where it stopped if interrupted. Costs are rough estimates from token counts.

---

## 📁 Project structure

```
FDA_GuidanceRAG/
├── .github/workflows/eval.yml   # CI: runs the quality gate on every pull request
├── corpus/                      # 84 FDA CMC guidance PDFs
├── data/                        # parsed text, chunks, Chroma vector store
├── ingest/                      # parse → chunk → embed
├── src/
│   ├── contracts.py             # shared Chunk / Answer / Retriever types
│   ├── config.py                # RETRIEVAL_MODE flag + retriever factory
│   ├── vector_retriever.py      # dense retrieval
│   ├── bm25_retriever.py        # keyword retrieval (keeps "211.100"-style tokens intact)
│   ├── hybrid_retriever.py      # weighted reciprocal rank fusion
│   ├── rerank_retriever.py      # local cross-encoder
│   ├── cohere_rerank_retriever.py  # hosted reranker, rate-limited for trial keys
│   ├── citation_validator.py    # per-sentence citation checks
│   └── pipeline.py              # LangGraph: retrieve → generate → validate → retry → refuse
├── prompts/answer_v1.yaml       # versioned, citation-enforcing prompt
├── eval/
│   ├── golden.jsonl             # the 86-question exam
│   ├── build_golden.py          # drafts, reviews, and validates the exam
│   ├── run_retrieval.py         # Part A
│   ├── run_generation.py        # Part B + Ragas judging
│   ├── gate.py                  # the CI quality gate
│   └── results/                 # every raw result and summary table
├── scripts/                     # compare_modes, measure_latency, build_doc_titles
├── api/server.py                # FastAPI: /api/ask and /api/meta for the web app
├── web/                         # React + TypeScript + Tailwind front end (Vite)
├── tests/                       # offline tests (pipeline, retrieval, API)
├── docs/                        # retrieval handoff, demo script, CI screenshots
└── app.py                       # Streamlit UI (lightweight fallback)
```

---

## 🛠️ Tech stack

| Layer | Tool |
|---|---|
| Orchestration | LangGraph |
| Embeddings | OpenAI `text-embedding-3-small` |
| Generation | OpenAI `gpt-4o-mini` |
| Vector store | ChromaDB |
| Keyword search | `rank_bm25` (BM25 Okapi) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local), Cohere `rerank-english-v3.0` |
| Evaluation | Ragas 0.4.4 (faithfulness, answer relevancy) + deterministic metrics |
| CI | GitHub Actions, required status check |
| PDF parsing | PyMuPDF |
| UI | React + TypeScript + Tailwind (Vite), served by a FastAPI backend; Streamlit fallback |

---

## 🧭 What's next

- Check that each cited chunk actually supports its sentence, not just that a citation exists
- Ask a clarifying question for vague input instead of answering or refusing
- Score "found both pages" for multi-page questions
- Calibrate a refusal threshold on the reranker score, on held-out questions
- Tracing and monitoring (latency, cost per request, quality over time)

---

## 📄 License

MIT — see [LICENSE](LICENSE).

---

<div align="center">
A portfolio project demonstrating production RAG practice:<br/>
hybrid retrieval, citation enforcement, measured evaluation, and CI-gated quality.
</div>
