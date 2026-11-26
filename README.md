<div align="center">

# 📋 FDA GuidanceRAG

### Ask FDA regulatory guidance documents a question. Get a cited answer — or an honest "I don't know."

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-black?style=for-the-badge)](https://www.langchain.com/langgraph)
[![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com/)
[![Chroma](https://img.shields.io/badge/ChromaDB-FF6F00?style=for-the-badge)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](#license)

</div>

---

## 🧠 What is this, in plain English?

Imagine handing an assistant a filing cabinet full of dense FDA regulatory documents — hundreds of pages about drug manufacturing, quality control, and CFR rules — and then just **asking it questions out loud**.

> *"What documentation is required for CMC postapproval manufacturing changes?"*

Instead of reading 80 pages yourself, **FDA GuidanceRAG** searches the right document, reads the relevant part, and answers you directly — with a footnote showing exactly which document and page it got that answer from. If it can't find a real answer, it says so instead of guessing.

This is what's called a **RAG system** (Retrieval-Augmented Generation) — the same underlying idea behind tools like ChatGPT, but restricted to only answer from a specific, trusted set of documents, with receipts for every claim it makes.

<div align="center">
<img src="https://img.shields.io/badge/🔍_Retrieve-4285F4?style=flat-square&color=4285F4" />
➡️
<img src="https://img.shields.io/badge/🤖_Generate-34A853?style=flat-square&color=34A853" />
➡️
<img src="https://img.shields.io/badge/✅_Validate-FBBC05?style=flat-square&color=FBBC05" />
➡️
<img src="https://img.shields.io/badge/📎_Cite_or_Abstain-EA4335?style=flat-square&color=EA4335" />
</div>

---

## ⚙️ What is this, technically?

A domain-specific "Ask My Docs" application over FDA CMC (Chemistry, Manufacturing, and Controls) guidance documents, built with:

- **Hybrid retrieval with reranking** — dense vector search (OpenAI embeddings + Chroma) fused with BM25 keyword search by weighted reciprocal rank, then re-ordered by a cross-encoder. Selectable at runtime via `RETRIEVAL_MODE`, so every configuration is measurable side by side
- **Citation-enforced generation** — every factual claim must cite a specific retrieved chunk, verified by a strict validator (not just prompted and hoped for)
- **Abstention on low-confidence answers** — if the retrieved context doesn't support an answer, the system says so instead of hallucinating
- **Retry logic** — a LangGraph state machine retries generation once if citations fail validation, before falling back to abstention
- **A working UI** — Streamlit app with expandable, clickable sources and per-query latency/token metrics

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[📄 84 FDA CMC<br/>Guidance PDFs] --> B[🔧 Parse<br/>text + page + section]
    B --> C[✂️ Chunk<br/>600 tokens, 100 overlap]
    C --> D[🧬 Embed<br/>OpenAI text-embedding-3-small]
    D --> E[(🗄️ ChromaDB<br/>vector store)]

    C --> L[🔤 BM25 index<br/>lexical]

    F[❓ User Question] --> G[🔍 Retrieve<br/>50 candidates]
    E --> G
    L --> G
    G --> M[⚖️ Fuse<br/>weighted RRF 0.6/0.4]
    M --> N[🎯 Rerank<br/>cross-encoder → top 5]
    N --> H[🤖 Generate<br/>GPT-4o-mini + citation prompt]
    H --> I{✅ Citations<br/>valid?}
    I -- No --> H
    I -- Yes --> J[📎 Cited Answer]
    I -- Still invalid --> K[🚫 Abstain]

    style A fill:#4285F4,color:#fff
    style E fill:#FF6F00,color:#fff
    style L fill:#FF6F00,color:#fff
    style N fill:#9C27B0,color:#fff
    style J fill:#34A853,color:#fff
    style K fill:#EA4335,color:#fff
```

---

## 📊 Project Status

| Stage | Status | Details |
|---|---|---|
| Corpus collection | ✅ Done | 84 FDA CMC guidance PDFs, validated text layers |
| Parsing | ✅ Done | 1,571 pages → page numbers + section headings extracted |
| Chunking | ✅ Done | 2,196 chunks (600 tokens, 100-token overlap) |
| Embedding + vector store | ✅ Done | All chunks embedded, stored in ChromaDB |
| Vector retriever | ✅ Done | Implements shared `Retriever` protocol |
| Prompt + citation enforcement | ✅ Done | Per-sentence/bullet citation requirement |
| LangGraph pipeline | ✅ Done | retrieve → generate → validate → retry → abstain |
| Citation validator | ✅ Done | Strict per-claim + range checking |
| Streamlit UI | ✅ Done | Working end-to-end demo |
| BM25 + hybrid retrieval | ✅ Done | Lexical index over the same chunks, fused with vector by weighted RRF |
| Cross-encoder reranking | ✅ Done | 50 candidates → top 5, local MiniLM (Cohere Rerank behind the same interface) |
| `RETRIEVAL_MODE` flag | ✅ Done | Runtime switch between all four stacks — the input to the ablation table |
| Golden evaluation set | ⬜ Next | 80 hand-verified Q&A pairs |
| Ragas + deterministic eval | ⬜ Planned | Recall@5, faithfulness, abstention precision/recall |
| CI gating | ⬜ Planned | GitHub Actions blocks regressions automatically |
| Failure analysis + full README | ⬜ Planned | Root-cause breakdown of worst-performing queries |

---

## 🔎 A real finding from testing

While testing retrieval quality, we discovered our corpus contains **41 citations of ICH Q7** (a well-known FDA guidance) inside other documents — but not the ICH Q7 document itself. Pure vector search consistently missed exact-term queries like *"ICH Q7"* in favor of semantically similar (but wrong) content.

This is a textbook illustration of *why hybrid search exists*: keyword search (BM25) reliably catches exact terms like citation numbers and CFR references that meaning-based vector search can miss. It's what motivated the hybrid retrieval stack described below.

---

## 🎛️ Retrieval modes

The whole point of building four retrieval stacks is being able to *compare* them. One flag selects which one runs, and every answer records the mode that produced it:

| `RETRIEVAL_MODE` | Stack |
|---|---|
| `vector` | Dense only — Chroma + `text-embedding-3-small` |
| `hybrid` | Vector + BM25, fused by weighted reciprocal rank (0.6 / 0.4) over a 50-candidate pool |
| `hybrid_rerank` | Hybrid candidates re-ordered by `cross-encoder/ms-marco-MiniLM-L-6-v2`, down to top 5 |
| `hybrid_rerank_cohere` | Same, using the Cohere Rerank API instead of the local model (needs `COHERE_API_KEY`) |

```bash
# Pick a mode for a run
RETRIEVAL_MODE=hybrid streamlit run app.py

# Or compare all of them on one query, retrieval only
python -m scripts.compare_modes "What does ICH Q7 require for equipment cleaning?"
```

The mode is also a keyword argument — `ask(query, mode="hybrid")` — which is how the evaluation runner will sweep all four configurations to produce the ablation table.

**Why fuse on rank rather than score?** Cosine similarity (roughly 0–1, bunched near the top) and BM25 (unbounded, corpus-dependent) aren't on a comparable scale, and normalizing one against the other needs a calibration we don't have. Reciprocal rank fusion only needs the orderings, so a chunk both retrievers like outranks one that only a single retriever put first.

**Why a cross-encoder on top?** The vector index uses a bi-encoder: query and chunk are embedded separately, so the model never sees them together. A cross-encoder scores the *pair* — much more accurate, far too slow to run over 2,196 chunks. Hence the two-stage shape: a cheap retriever proposes 50 candidates, the cross-encoder re-orders them, the top 5 reach the model. Reranking also produces a confidence score for the best chunk (`Answer.retrieval_score`), which is the signal the abstention threshold gets calibrated on.

### Ablation table

*Pending — this is what the Day 2 evaluation run fills in, over the 80-question golden set.*

| Mode | Recall@5 | MRR | Faithfulness | Abstention precision | Abstention recall | p50 latency | Cost / 100 q |
|---|---|---|---|---|---|---|---|
| `vector` | — | — | — | — | — | — | — |
| `hybrid` | — | — | — | — | — | — | — |
| `hybrid_rerank` | — | — | — | — | — | — | — |
| `hybrid_rerank_cohere` | — | — | — | — | — | — | — |

Until those numbers exist, the default mode (`hybrid_rerank`) and the fusion weights (0.6 / 0.4) are starting points chosen on expectation, not measurements. The table is what decides them.

---

## 🚀 Quick Start

```bash
# Clone and set up
git clone https://github.com/Prashasti9/FDA_GuidanceRAG.git
cd FDA_GuidanceRAG
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Add your OpenAI API key
echo "OPENAI_API_KEY=your_key_here" > .env

# Run the full pipeline (if starting from scratch)
python -m ingest.parse
python -m ingest.chunk
python -m ingest.embed

# Launch the app
streamlit run app.py

# Run the test suite (offline — no API key or model download needed)
python -m pytest tests/ -q
```

The first run in `hybrid_rerank` mode downloads the cross-encoder (~90 MB) from HuggingFace and caches it under `~/.cache/huggingface`. `hybrid_rerank_cohere` additionally needs `COHERE_API_KEY` in `.env`.

---

## 📁 Project Structure

```
FDA_GuidanceRAG/
├── corpus/                  # 84 raw FDA CMC guidance PDFs
├── data/
│   ├── parsed.jsonl         # extracted text + page + section per page
│   ├── chunks.jsonl         # 600-token chunks with metadata
│   └── chroma/              # vector store
├── ingest/
│   ├── parse.py             # PDF → structured text
│   ├── chunk.py             # text → token-based chunks
│   └── embed.py             # chunks → embeddings → Chroma
├── src/
│   ├── contracts.py          # shared Chunk / Answer / Retriever definitions
│   ├── config.py             # RETRIEVAL_MODE flag + retriever factory
│   ├── vector_retriever.py   # dense vector retrieval
│   ├── bm25_retriever.py     # lexical retrieval over the same chunks
│   ├── hybrid_retriever.py   # weighted reciprocal rank fusion
│   ├── rerank_retriever.py   # local cross-encoder rerank (+ top_score)
│   ├── cohere_rerank_retriever.py  # same interface, hosted reranker
│   ├── citation_validator.py # strict citation checking
│   └── pipeline.py           # LangGraph: retrieve → generate → validate
├── prompts/
│   └── answer_v1.yaml        # citation-enforcing prompt template
├── scripts/
│   └── compare_modes.py      # side-by-side retrieval across all modes
├── tests/                     # offline tests for the retrieval stacks
├── docs/
│   ├── retrieval-handoff.md  # how to consume the retrieval layer (for the eval track)
│   └── demo-script.md        # shot list for the demo video
├── app.py                     # Streamlit UI
└── PROGRESS.md                 # running project log
```

---

## 🎬 Demo Video

*A 2-minute walkthrough is coming soon — see the suggested script in [`docs/demo-script.md`](docs/demo-script.md).*

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| Orchestration | LangGraph |
| Embeddings | OpenAI `text-embedding-3-small` |
| Generation | OpenAI `gpt-4o-mini` |
| Vector store | ChromaDB |
| Keyword search | `rank_bm25` (BM25 Okapi) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local), Cohere Rerank (optional) |
| PDF parsing | PyMuPDF |
| UI | Streamlit |
| CI/testing (planned) | GitHub Actions, Ragas |

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built as a portfolio project to demonstrate production-grade RAG patterns:<br/>
hybrid retrieval, citation enforcement, abstention, and CI-gated evaluation.
</div>
