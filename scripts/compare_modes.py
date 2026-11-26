"""Side-by-side retrieval comparison across the three RETRIEVAL_MODE stacks.

Retrieval only — no generation, no cost beyond query embeddings. This is the
qualitative check that the modes actually differ; the quantitative version is
the Day 2 ablation over the golden question set.

    python -m scripts.compare_modes "What does ICH Q7 require for cleaning?"
"""

import sys
import time

from src.config import RETRIEVAL_MODES, get_retriever

DEFAULT_QUERIES = [
    "What does ICH Q7 require for equipment cleaning documentation?",
    "What documentation belongs in an annual report for CMC postapproval changes?",
]


def compare(query: str, k: int = 5) -> None:
    print(f"\n{'=' * 78}\nQUERY: {query}\n{'=' * 78}")

    per_mode: dict[str, list] = {}
    for mode in RETRIEVAL_MODES:
        try:
            retriever = get_retriever(mode)
            t0 = time.time()
            chunks = retriever.retrieve(query, k=k)
        except Exception as e:
            print(f"\n--- {mode} --- unavailable: {e}")
            continue

        elapsed = (time.time() - t0) * 1000
        per_mode[mode] = chunks
        top_score = getattr(retriever, "top_score", None)

        header = f"\n--- {mode} --- {elapsed:.0f} ms"
        if top_score is not None:
            header += f" | top_score {top_score:+.3f}"
        print(header)
        for rank, chunk in enumerate(chunks, 1):
            print(f"  {rank}. {chunk.source} p{chunk.page} — {chunk.text[:70].strip()!r}")

    if len(per_mode) > 1:
        print("\nOverlap with `vector` (shared chunks in top-k):")
        baseline = {c.id for c in per_mode.get("vector", [])}
        for mode, chunks in per_mode.items():
            if mode == "vector":
                continue
            shared = len(baseline & {c.id for c in chunks})
            print(f"  {mode}: {shared}/{len(chunks)}")


if __name__ == "__main__":
    queries = sys.argv[1:] or DEFAULT_QUERIES
    for q in queries:
        compare(q)
